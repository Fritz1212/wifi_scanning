import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class _GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd=1.0):
    """Gradient Reversal Layer (GRL) untuk penalti adversarial disentanglement (Eq. 3)."""
    return _GradReverse.apply(x, lambd)


def physics_augment(x):
    """
    Physics-informed augmentations (Section III.B):
    1. Co-located antenna permutation (ARC-Fi [12])
    2. Penggantian profil DC multipath statis ruang + jitter gain subcarrier (WiSR [9])
    3. Temporal onset jitter ringan + Gaussian perturbation (WiSGP [10])
    x: (B, 3, 30, N_t)
    """
    B, A, S, T = x.shape
    device = x.device

    # 1. Acak urutan 3 antena co-located per sampel
    perm = torch.argsort(torch.rand(B, A, device=device), dim=1)
    idx = perm.view(B, A, 1, 1).expand(B, A, S, T)
    x_aug = torch.gather(x, dim=1, index=idx)

    # 2. Pisahkan gerak dinamis dari DC statis ruang, lalu pasang latar ruang acak
    dyn = x_aug - x_aug.mean(dim=-1, keepdim=True)
    scale = 1.0 + 0.15 * torch.randn(B, 1, S, 1, device=device, dtype=x.dtype)
    new_static = 1.0 * torch.randn(B, A, S, 1, device=device, dtype=x.dtype)
    x_aug = dyn * scale + new_static

    # 3. Temporal onset jitter (±12 sampel waktu) + noise ringan + re-normalisasi
    shift_t = int(torch.randint(-12, 13, (1,), device=device).item())
    if shift_t != 0:
        x_aug = torch.roll(x_aug, shifts=shift_t, dims=-1)
    x_aug = x_aug + 0.05 * torch.randn_like(x_aug)
    mean = x_aug.mean(dim=(1, 2, 3), keepdim=True)
    std = x_aug.std(dim=(1, 2, 3), keepdim=True) + 1e-6
    return (x_aug - mean) / std


def hsic_loss(zc, zd):
    """
    Batch-Standardized Linear + RBF-Kernel HSIC independence penalty (Eq. 3).
    Selalu dihitung dalam float32 murni (autocast disabled) agar bebas underflow FP16.
    """
    with torch.amp.autocast("cuda", enabled=False):
        zc_f = zc.float()
        zd_f = zd.float()
        B = zc_f.size(0)
        if B < 4:
            return torch.tensor(0.0, device=zc.device)

        zc_std = (zc_f - zc_f.mean(dim=0, keepdim=True)) / (zc_f.std(dim=0, keepdim=True) + 1e-4)
        zd_std = (zd_f - zd_f.mean(dim=0, keepdim=True)) / (zd_f.std(dim=0, keepdim=True) + 1e-4)

        cross_cov = torch.matmul(zc_std.T, zd_std) / (B - 1.0)
        linear_hsic = cross_cov.pow(2).mean()

        zc_n = F.normalize(zc_std, dim=-1)
        zd_n = F.normalize(zd_std, dim=-1)

        dist_c = (2.0 - 2.0 * torch.matmul(zc_n, zc_n.T)).clamp(min=0.0)
        dist_d = (2.0 - 2.0 * torch.matmul(zd_n, zd_n.T)).clamp(min=0.0)

        sigma_c = dist_c.detach().mean() + 1e-5
        sigma_d = dist_d.detach().mean() + 1e-5

        K = torch.exp(-dist_c / (2.0 * sigma_c))
        L = torch.exp(-dist_d / (2.0 * sigma_d))

        Kc = K - K.mean(dim=0, keepdim=True) - K.mean(dim=1, keepdim=True) + K.mean()
        Lc = L - L.mean(dim=0, keepdim=True) - L.mean(dim=1, keepdim=True) + L.mean()
        rbf_hsic = ((Kc * Lc).sum() / ((B - 1.0) ** 2)).clamp(min=0.0)

        return linear_hsic + rbf_hsic


def extract_geom_descriptor(x):
    """
    phi_geom(x): Deskriptor geometris spasial O(N) bebas sorting dari statistik stasioner ruang.
    Menggabungkan:
      - Profil rata-rata statis per (antena, subcarrier) -> (B, 90)
      - Deviasi antar-antena (sudut/geometri kasar) -> (B, 90)
      - Gradien antar-subcarrier (frequency-selective multipath slope) -> (B, 87)
      - Kovariansi spasial antar-antena 3x3 -> (B, 9)
    Output: (B, 276) L2-normalized.
    """
    with torch.amp.autocast("cuda", enabled=False):
        x_f = x.float()
        static_mean = x_f.mean(dim=-1)  # (B, A, S) - cepat O(N) tanpa GPU sort
        ant_diff = static_mean - static_mean.mean(dim=1, keepdim=True)  # (B, A, S)
        sub_diff = static_mean[:, :, 1:] - static_mean[:, :, :-1]  # (B, A, S-1)
        mean_c = static_mean - static_mean.mean(dim=-1, keepdim=True)
        ant_cov = torch.bmm(mean_c, mean_c.transpose(1, 2)) / float(static_mean.size(-1))  # (B, A, A)
        feat = torch.cat(
            [
                static_mean.flatten(1),
                ant_diff.flatten(1),
                sub_diff.flatten(1),
                ant_cov.flatten(1),
            ],
            dim=1,
        )
        return F.normalize(feat, dim=-1)


class RELAYModel(nn.Module):
    """
    Arsitektur RELAY (Section III.B & III.C — Cepat FP16 + Anti-Leakage + Temporal Pyramid):
      - Cabang konten E_theta^c: memproses [x_dyn, x_smooth] melalui Conv2d + 4-Segment Temporal
        Pyramid Pooling agar urutan gerak (awal -> tengah -> akhir) terjaga penuh & cepat di FP16.
      - Cabang domain E_theta^d: murni berbasis statistik spasial stasioner (mean, std, ant_cov,
        subcarrier slope) tanpa sumbu urutan waktu gestur -> mencegah activity leakage.
      - Adversarial GRL heads (Eq. 3) selama Stage 1: menghapus sisa informasi gestur dari z^d
        dan mengurangi kebocoran domain di z^c.
      - Conditioned Classifier Head g_phi([z^c; e_ctx]) dengan FiLM residual terbatas.
    """

    def __init__(self, n_classes=6, dim_c=64, dim_d=8, in_antennas=3, n_source_domains=12, zd_noise_std=0.15):
        super().__init__()
        self.dim_c = dim_c
        self.dim_d = dim_d
        self.in_antennas = in_antennas
        self.n_source_domains = n_source_domains
        self.zd_noise_std = zd_noise_std
        self.geom_dim = in_antennas * 30 * 2 + in_antennas * 29 + in_antennas * in_antennas

        # 1. Content Encoder E_theta^c: [x_dyn, x_smooth_lowpass] -> Conv2d -> 4-segmen temporal
        self.content_conv = nn.Sequential(
            nn.Conv2d(in_antennas * 2, 32, kernel_size=(3, 7), stride=(2, 2), padding=(1, 3)),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2)),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2)),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1)),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        # 4 segmen urutan waktu (Q1..Q4) -> 128 * 4 = 512 fitur berurutan (100% paralel di GPU)
        self.proj_c = nn.Sequential(
            nn.Linear(128 * 4, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(192, dim_c),
            nn.LayerNorm(dim_c),
        )

        # 2. Domain Encoder E_theta^d: MURNI dari profil spasial statis L2-normalized (rho)
        #    Tanpa sub_std / amplitudo gerak agar bebas activity leakage (PR A / C1)
        self.domain_encoder = nn.Sequential(
            nn.Linear(self.geom_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, dim_d),
            nn.LayerNorm(dim_d),
        )

        # 3. Decoder D_psi(z^c, z^d) berbasis fisika propagasi CSI (Eq. 2)
        self.dec_static = nn.Sequential(
            nn.Linear(dim_d, 128),
            nn.GELU(),
            nn.Linear(128, in_antennas * 30 * 2),
        )
        self.geom_head = nn.Linear(dim_d, self.geom_dim)

        self.dec_fc_dyn = nn.Linear(dim_c, 128 * 4 * 16)
        self.decoder_conv_dyn = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.ConvTranspose2d(32, in_antennas, kernel_size=4, stride=2, padding=1),
        )

        # 4. Adversarial Heads (GRL — Eq. 3, hanya aktif saat Stage 1 training)
        self.adv_activity_from_zd = nn.Sequential(
            nn.Linear(dim_d, 64),
            nn.GELU(),
            nn.Linear(64, n_classes),
        )
        self.adv_domain_from_zc = nn.Sequential(
            nn.Linear(dim_c, 64),
            nn.GELU(),
            nn.Linear(64, max(2, n_source_domains)),
        )

        # 5. Conditioned Classifier Head g_phi([z^c; e_ctx]) dengan FiLM + Residual Gate
        self.cls_base = nn.Sequential(
            nn.Linear(dim_c, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.ctx_film = nn.Sequential(
            nn.Linear(dim_d, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 256),  # -> gamma (128), beta (128)
        )
        nn.init.normal_(self.ctx_film[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.ctx_film[-1].bias)
        self.cls_head = nn.Linear(128, n_classes)

    def encode_content(self, x):
        # Hilangkan DC 0-Hz + buat kanal low-pass envelope (kernel waktu 9) agar noise RF teredam
        x_dyn = x - x.mean(dim=-1, keepdim=True)
        x_dyn = x_dyn / (x_dyn.std(dim=(1, 2, 3), keepdim=True) + 1e-6)
        x_lp = F.avg_pool2d(x_dyn, kernel_size=(1, 9), stride=(1, 1), padding=(0, 4))
        x_lp = x_lp / (x_lp.std(dim=(1, 2, 3), keepdim=True) + 1e-6)
        x_c_in = torch.cat([x_dyn, x_lp], dim=1)  # (B, 6, 30, N_t)

        feat_map = self.content_conv(x_c_in)  # (B, 128, H', T')
        # Pertahankan 4 kuartal urutan waktu (awal -> tengah-awal -> tengah-akhir -> akhir)
        pyr = F.adaptive_avg_pool2d(feat_map, (1, 4)).flatten(1)  # (B, 512)
        return self.proj_c(pyr)

    def encode_domain(self, x, rho=None):
        if rho is None:
            rho = extract_geom_descriptor(x)
        # Murni profil spasial statis L2-normalized + Information Bottleneck noise saat training
        # agar drift halus non-ruangan (postur antar blok gestur) terhapus otomatis
        zd = self.domain_encoder(rho.to(dtype=x.dtype))
        if self.training and self.zd_noise_std > 0.0:
            zd = zd + self.zd_noise_std * torch.randn_like(zd)
        return zd

    def encode(self, x):
        zc = self.encode_content(x)
        zd = self.encode_domain(x)
        return zc, zd

    def decode_geom(self, zd):
        return F.normalize(self.geom_head(zd), dim=-1)

    def decode(self, zc, zd, target_hw):
        B = zc.size(0)
        n_sub = target_hw[0]

        st_params = self.dec_static(zd).view(B, 2, self.in_antennas, 30, 1)
        if n_sub != 30:
            st_params = F.interpolate(
                st_params.view(B * 2, self.in_antennas, 30, 1),
                size=(n_sub, 1),
                mode="bilinear",
                align_corners=False,
            ).view(B, 2, self.in_antennas, n_sub, 1)
        x_static = st_params[:, 0]
        x_gain = 1.0 + 0.5 * torch.tanh(st_params[:, 1])

        h_dyn = self.dec_fc_dyn(zc).view(B, 128, 4, 16)
        x_dyn = self.decoder_conv_dyn(h_dyn)
        x_dyn = F.interpolate(x_dyn, size=target_hw, mode="bilinear", align_corners=False)
        x_dyn = x_dyn - x_dyn.mean(dim=-1, keepdim=True)

        return x_static + x_gain * x_dyn

    def classify(self, zc, e_ctx=None):
        h = self.cls_base(zc)
        if e_ctx is not None:
            e_n = F.layer_norm(e_ctx.to(dtype=h.dtype), (self.dim_d,))
            gamma, beta = self.ctx_film(e_n).chunk(2, dim=-1)
            h = h * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * torch.tanh(beta)
        return self.cls_head(h)


class SpatialMemory:
    """
    Implementasi Stage 2 & Algorithm 1: Spatially-Indexed Retrieval Memory M.
    """

    def __init__(self, device="cpu"):
        self.device = device
        self.rhos = []
        self.embs = []

    def __len__(self):
        if not self.rhos:
            return 0
        return sum(r.size(0) for r in self.rhos)

    @torch.no_grad()
    def insert(self, model, x_ref):
        """Sisipkan satu batch tangkapan referensi tanpa label ke memori M."""
        model.eval()
        x_ref = x_ref.to(self.device)
        rho = extract_geom_descriptor(x_ref)
        zd = model.encode_domain(x_ref, rho=rho)
        self.rhos.append(rho.detach().float())
        self.embs.append(zd.detach().float())

    @torch.no_grad()
    def calibrate_threshold(self, quantile=0.05, margin=0.02):
        """
        Kalibrasi otomatis ambang Out-of-Memory delta berbasis kuantil leave-one-out
        pada entri referensi tanpa label di memori M (conformal reliability, Section III.D [32]).
        """
        if not self.rhos:
            return 0.5
        rho_bank = torch.cat(self.rhos, dim=0)  # (M, d_rho)
        M = rho_bank.size(0)
        if M < 4:
            return 0.5
        sim = torch.matmul(rho_bank, rho_bank.T)
        sim.fill_diagonal_(-1.0)
        loo_max = sim.max(dim=-1).values
        delta = float(torch.quantile(loo_max.float(), quantile).item()) - margin
        return max(0.3, min(0.99, delta))

    @torch.no_grad()
    def retrieve(self, x_query, top_k=5, tau=0.02, delta=0.5):
        """
        Mengembalikan konteks berbobot (sum w_m e_m), flag OUT-OF-MEMORY, dan skor kemiripan maks.
        """
        if not self.rhos:
            raise RuntimeError("SpatialMemory M masih kosong. Panggil insert() terlebih dahulu.")

        rho_bank = torch.cat(self.rhos, dim=0)  # (M, d_rho)
        emb_bank = torch.cat(self.embs, dim=0)  # (M, d_d)

        rho_q = extract_geom_descriptor(x_query.to(self.device))  # (B, d_rho)
        sim = torch.matmul(rho_q, rho_bank.T)  # Cosine similarity (B, M)

        k = min(top_k, rho_bank.size(0))
        top_vals, top_idx = torch.topk(sim, k=k, dim=-1)  # (B, K)

        max_sim = top_vals[:, 0]
        oom_flag = max_sim < delta  # Cabang Algorithm 1 baris 4

        weights = F.softmax(top_vals / tau, dim=-1)  # Eq. (5)
        selected_embs = emb_bank[top_idx]  # (B, K, d_d)
        ctx = (weights.unsqueeze(-1) * selected_embs).sum(dim=1)  # (B, d_d)
        return ctx, oom_flag, max_sim

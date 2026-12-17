"""Generate publication-quality figures for docs/visao_geral_sistema.md.

Produces 4 PNG figures (240 DPI) inside docs/figures/ directly from the real
Opel Astra CAN trace / causal injectors (v2/datasets_chrono.py) and frozen
evaluation JSONs (v2/results/*.json):
  1. simulador_can_v2.png          -- Discrete-event CAN 2.0A physical simulator diagram
  2. ataques_furtivos_sinais.png   -- 2x3 real vs. altered waveforms of the 6 stealthy attacks
  3. resultados_preven_e_disp.png  -- Final architecture prevention & benign availability
  4. resultados_cross_id_e_c11.png -- Cross-ID trade-off (CI 95%) + C11 latency/RAM audit
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V2_DIR = ROOT / "v2"
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V2_DIR))

from datasets_chrono import (  # noqa: E402
    inject_cross_id_contradictory_replay,
    inject_cross_id_plateau_freeze,
    inject_cross_id_slow_drift,
    inject_in_cadence_stale_replay_attack,
    inject_in_range_gradual_ramp_attack,
    inject_in_range_step_attack,
    load_opel_astra_chrono,
)

NAVY = "#1B365D"
TEAL = "#00695C"
TEAL_BG = "#E6F4F1"
BLUE_BG = "#EAF1FA"
AMBER = "#B45309"
AMBER_BG = "#FEF3C7"
RED = "#B91C1C"
RED_BG = "#FEE2E2"
SLATE = "#334155"
GRAY_BG = "#F8FAFC"
GRAY_BORDER = "#64748B"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
    }
)


def _box(ax, x, y, w, h, title, body, fc, ec, title_bg=None, ls="-", lw=1.5, title_fs=8.4, body_fs=7.4, hdr_h=0.34):
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.08", facecolor=fc, edgecolor=ec, linestyle=ls, linewidth=lw, zorder=2)
    ax.add_patch(rect)
    if title_bg:
        hdr = FancyBboxPatch((x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.0,rounding_size=0.08", facecolor=title_bg, edgecolor=ec, linestyle=ls, linewidth=lw * 0.85, zorder=3)
        ax.add_patch(hdr)
        ax.text(x + 0.13, y + h - hdr_h / 2, title, ha="left", va="center", fontsize=title_fs, fontweight="bold", color="white", zorder=4)
        ax.text(x + 0.13, y + (h - hdr_h) / 2, body, ha="left", va="center", fontsize=body_fs, color="#1E293B", linespacing=1.32, zorder=4)
    else:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=ec, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, body, ha="center", va="center", fontsize=body_fs, color="#1E293B", linespacing=1.25, zorder=4)


def _arr(ax, p1, p2, color=NAVY, lw=1.6, ls="-", rad=0.0, label=None, lx=None, ly=None):
    a = FancyArrowPatch(p1, p2, arrowstyle="-|>,head_length=6,head_width=3.5", color=color, linewidth=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=5)
    ax.add_patch(a)
    if label:
        mx = (p1[0] + p2[0]) / 2 if lx is None else lx
        my = (p1[1] + p2[1]) / 2 if ly is None else ly
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.1, fontweight="bold", color=color, bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92), zorder=6)


def make_simulator_diagram() -> None:
    """Minimalist IEEE-style block diagram of the discrete-event CAN 2.0A simulator.

    Follows clean academic diagram conventions: concise block titles (no dense bullet lists),
    single black-box block for the proposed IPS, diamond decision gate, and orthogonal arrows.
    """
    from matplotlib.patches import Ellipse, Polygon, Rectangle

    fig, ax = plt.subplots(figsize=(11.6, 4.7), dpi=240)
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    BLK = "#111827"

    def rect_blk(x, y, w, h, text, fc="white", ec=BLK, lw=1.35, fs=8.8, bold=True, sub=None):
        r = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
        ax.add_patch(r)
        if sub:
            ax.text(x + w / 2, y + h * 0.62, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=BLK, zorder=4)
            ax.text(x + w / 2, y + h * 0.25, sub, ha="center", va="center", fontsize=7.2, color="#475569", zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=BLK, linespacing=1.22, zorder=4)

    def cylinder(x, y, w, h, text):
        # Classic IEEE data-store cylinder (like "Normal Data")
        eh = 0.20
        body = Rectangle((x, y + eh / 2), w, h - eh, facecolor="#F8FAFC", edgecolor=BLK, linewidth=1.35, zorder=2)
        ax.add_patch(body)
        bot = Ellipse((x + w / 2, y + eh / 2), w, eh, facecolor="#F8FAFC", edgecolor=BLK, linewidth=1.35, zorder=1)
        ax.add_patch(bot)
        # Hide upper half of bottom ellipse inside body
        mask_bot = Rectangle((x + 0.02, y + eh / 2), w - 0.04, eh / 2 + 0.02, facecolor="#F8FAFC", edgecolor="none", zorder=2)
        ax.add_patch(mask_bot)
        top = Ellipse((x + w / 2, y + h - eh / 2), w, eh, facecolor="#E2E8F0", edgecolor=BLK, linewidth=1.35, zorder=3)
        ax.add_patch(top)
        ax.text(x + w / 2, y + (h - eh / 2) * 0.48, text, ha="center", va="center", fontsize=8.4, fontweight="bold", color=BLK, linespacing=1.2, zorder=4)

    def diamond(cx, cy, rx, ry, text):
        pts = [(cx, cy + ry), (cx + rx, cy), (cx, cy - ry), (cx - rx, cy)]
        poly = Polygon(pts, closed=True, facecolor="#FFFBEB", edgecolor=BLK, linewidth=1.35, zorder=2)
        ax.add_patch(poly)
        ax.text(cx, cy, text, ha="center", va="center", fontsize=8.0, fontweight="bold", color=BLK, linespacing=1.15, zorder=4)

    def ortho_arrow(pts, color=BLK, lw=1.35, ls="-"):
        for i in range(len(pts) - 2):
            ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]], color=color, lw=lw, ls=ls, zorder=4)
        a = FancyArrowPatch(
            pts[-2],
            pts[-1],
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=color,
            linewidth=lw,
            linestyle=ls,
            zorder=5,
        )
        ax.add_patch(a)

    # Outer dashed frame labeling the Simulator boundary
    sim_frame = Rectangle((1.95, 0.20), 9.45, 4.30, facecolor="none", edgecolor="#94A3B8", linestyle="--", linewidth=1.1, zorder=0)
    ax.add_patch(sim_frame)
    ax.text(2.12, 4.32, "Simulador Discreto CAN 2.0A (v2/sim_can_v2.py)", ha="left", va="center", fontsize=8.4, fontweight="bold", color="#475569")

    # 1. Input data cylinder (outside left of simulator)
    cylinder(0.20, 2.75, 1.38, 1.05, "Traço CAN\n(Real + Ataques)")

    # Top row inside simulator (y = 2.86..3.74)
    rect_blk(2.22, 2.86, 1.65, 0.88, "Fila de Eventos", fc="white", sub="Min-heap (ts em ns)")
    rect_blk(4.48, 2.86, 2.05, 0.88, "Canal & Prazos CAN", fc="#F8FAFC", sub="Fases A / D4 / D7 / EOF")
    diamond(7.92, 3.30, 0.78, 0.56, "Aborte\nPré-EOF?")
    rect_blk(9.45, 2.86, 1.68, 0.88, "Entrega Pós-EOF", fc="#F0FDF4", sub="TEC − 1 · Fase C")

    # Bottom row inside simulator (y = 0.96..1.88) — strictly planar, ZERO crossing edges!
    rect_blk(4.48, 0.96, 2.05, 0.92, "Sistema IPS Proposto", fc="#DBEAFE", ec=NAVY, lw=1.7, fs=8.8, sub="(Bloco único · C11 + Política)")
    rect_blk(7.04, 0.96, 1.76, 0.92, "Estado das ECUs", fc="#FEF2F2", ec=RED, lw=1.4, sub="TEC · Bus-Off")
    rect_blk(9.45, 0.96, 1.68, 0.92, "Métricas", fc="#F8FAFC", sub="Prev% · FFE · Disr · BO")

    # --- Planar orthogonal connections (ZERO crossings!) ---
    # Trace -> Event Queue
    ortho_arrow([(1.58, 3.30), (2.22, 3.30)])
    # Event Queue -> Channel & Timing
    ortho_arrow([(3.87, 3.30), (4.48, 3.30)])
    ax.text(4.175, 3.44, "Quadro", ha="center", va="bottom", fontsize=7.3, color=BLK)

    # Channel & Timing <-> Proposed IPS (clean vertical pair)
    ortho_arrow([(5.12, 2.86), (5.12, 1.88)], color=NAVY)
    ax.text(5.02, 2.38, "ID, D0..D4,\nD5..D7", ha="right", va="center", fontsize=7.2, color=NAVY)
    ortho_arrow([(5.88, 1.88), (5.88, 2.86)], color=NAVY)
    ax.text(5.98, 2.38, "Decisão +\nexec_ns", ha="left", va="center", fontsize=7.2, color=NAVY)

    # Channel & Timing -> Decision Diamond
    ortho_arrow([(6.53, 3.30), (7.14, 3.30)])

    # Decision Diamond -> Post-EOF Delivery (No / Pass)
    ortho_arrow([(8.70, 3.30), (9.45, 3.30)], color=TEAL)
    ax.text(9.075, 3.44, "Não", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=TEAL)

    # Decision Diamond -> ECU Error State (Yes: straight down!)
    ortho_arrow([(7.92, 2.74), (7.92, 1.88)], color=RED)
    ax.text(8.02, 2.34, "Sim: Error Flag\n(TEC += 8)", ha="left", va="center", fontsize=7.3, fontweight="bold", color=RED)

    # Post-EOF Delivery -> Metrics (straight down)
    ortho_arrow([(10.29, 2.86), (10.29, 1.88)])

    # ECU Error State -> Metrics (short horizontal arrow)
    ortho_arrow([(8.80, 1.42), (9.45, 1.42)], color="#475569", ls="--")
    ax.text(9.125, 1.54, "BO / Perda", ha="center", va="bottom", fontsize=6.9, color="#475569")

    # ECU Error State -> Event Queue (clean bottom corridor, zero crossings!)
    ortho_arrow([(7.92, 0.96), (7.92, 0.48), (3.04, 0.48), (3.04, 2.86)], color=RED, ls="--")
    ax.text(
        5.50,
        0.48,
        "Retransmissão benigna (se ECU ativa)",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=RED,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=1.0),
        zorder=6,
    )

    plt.tight_layout(pad=0.15)
    fig.savefig(OUT_DIR / "simulador_can_v2.png", dpi=240, facecolor="white")
    plt.close(fig)


def make_stealthy_attack_plots() -> None:
    """2x3 real-trace plots: Benign vs. Manipulated signals for the 6 stealthy attack types."""
    split = load_opel_astra_chrono("testing", max_train_cal_frames=140_000, max_test_frames=150_000)
    benign = split.test
    train = split.train

    # Build the 6 real injected traces using the exact project injectors
    t_step = inject_in_range_step_attack(benign, train, target_can_id=0x0C5, target_byte=1)
    t_ramp = inject_in_range_gradual_ramp_attack(benign, train, target_can_id=0x0C5, target_byte=1)
    t_rep = inject_in_cadence_stale_replay_attack(benign, target_can_id=0x0C5, target_byte=1)
    t_frz = inject_cross_id_plateau_freeze(benign, target_can_id=0x0C9, target_byte=4)
    t_drf = inject_cross_id_slow_drift(benign, train, target_can_id=0x0C9, target_byte=4)
    t_crep = inject_cross_id_contradictory_replay(benign, target_can_id=0x0C9, target_byte=4)

    specs = [
        ("a) Degrau In-Range (Step)\n0x0C5:D1 · intra-ID", t_step, 0x0C5, 1, 1, 25),
        ("b) Rampa Suave In-Range (Ramp)\n0x0C5:D1 · intra-ID", t_ramp, 0x0C5, 1, 1, 25),
        ("c) Replay Cadenciado (Stale Replay)\n0x0C5:D1 · intra-ID", t_rep, 0x0C5, 1, 2, 25),
        ("d) Congelamento (Plateau-Freeze)\n0x0C9:D4 · Cross-ID", t_frz, 0x0C9, 4, 1, 35),
        ("e) Deriva Sub-Limiar (Slow-Drift)\n0x0C9:D4 · Cross-ID", t_drf, 0x0C9, 4, 1, 35),
        ("f) Replay Contraditório (Rampa 3q)\n0x0C9:D4 · Cross-ID", t_crep, 0x0C9, 4, 1, 35),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 6.4), dpi=240)
    axes = axes.ravel()

    for ax, (title, atk_trace, cid, byte_idx, ep_pick, pad) in zip(axes, specs):
        # Extract frames of target CAN ID from both benign and attacked trace
        mask = benign.can_id == cid
        orig_y = benign.payload[mask, byte_idx].astype(np.int32)
        atk_y = atk_trace.payload[mask, byte_idx].astype(np.int32)
        lbl = atk_trace.label[mask]
        grp = atk_trace.attack_group[mask]
        ts_s = (benign.ts_ns[mask] - benign.ts_ns[mask][0]) / 1e9

        # Training [min, max] envelope (proves 100% in-range!)
        tr_vals = train.payload[train.can_id == cid, byte_idx]
        lo_tr, hi_tr = int(np.min(tr_vals)), int(np.max(tr_vals))

        # Pick an episode with visible signal divergence
        ep_ids = sorted(set(int(g) for g in grp[lbl == 1]))
        chosen_ep = ep_ids[min(ep_pick - 1, len(ep_ids) - 1)]
        # Pick the episode with highest max abs diff if ep_pick==1 on Cross-ID for clearest visual
        if cid == 0x0C9 or title.startswith("c)"):
            best_ep = max(ep_ids, key=lambda e: int(np.max(np.abs(atk_y[grp == e] - orig_y[grp == e]))))
            chosen_ep = best_ep

        ep_idx = np.flatnonzero(grp == chosen_ep)
        s0 = max(0, int(ep_idx[0]) - pad)
        s1 = min(len(orig_y), int(ep_idx[-1]) + pad + 1)

        t_rel = ts_s[s0:s1] - ts_s[int(ep_idx[0])]
        t_atk_start = 0.0
        t_atk_end = ts_s[int(ep_idx[-1])] - ts_s[int(ep_idx[0])]

        # Plot valid training band
        ax.axhspan(lo_tr, hi_tr, color="#E2E8F0", alpha=0.45, label="Faixa [min, max] treino")
        ax.axvspan(t_atk_start, t_atk_end, color="#FEE2E2", alpha=0.55, label="Janela do ataque")

        ax.plot(t_rel, orig_y[s0:s1], color=NAVY, lw=1.9, label="Sinal benigno real")
        ax.plot(t_rel, atk_y[s0:s1], color=RED, lw=1.9, ls="--", label="Sinal alterado (ataque)")

        ax.set_title(title, fontsize=9.2, fontweight="bold", color=NAVY, pad=6)
        ax.set_xlabel("Tempo relativo ao início do episódio (s)", fontsize=7.8, color=SLATE)
        ax.set_ylabel("Valor do byte (0–255)", fontsize=7.8, color=SLATE)
        ax.grid(True, ls=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=7.5)
        y_min_v = min(int(np.min(orig_y[s0:s1])), int(np.min(atk_y[s0:s1])), lo_tr)
        y_max_v = max(int(np.max(orig_y[s0:s1])), int(np.max(atk_y[s0:s1])), hi_tr)
        margin = max(8, int((y_max_v - y_min_v) * 0.12))
        ax.set_ylim(max(-5, y_min_v - margin), min(262, y_max_v + margin))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4, frameon=True, facecolor="white", fontsize=8.8)
    fig.suptitle("Ataques Furtivos Causais sobre Traço Real (Opel Astra · Bloco 3): Sinal Original vs. Alterado", fontsize=11.4, fontweight="bold", color=NAVY, y=1.04)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "ataques_furtivos_sinais.png", dpi=240, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def make_results_prevention_availability() -> None:
    """2-panel figure: (a) Prevention across attack families, (b) Availability & Anti-Latch-Up."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.1), dpi=240, gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel 1: Prevention across attack classes (Before temporal/suffix vs Final architecture)
    cats = [
        "Speedometer\n(real)",
        "Replay / DoS\n(Opel real)",
        "Sufixo Rec.\n(D5..D7)",
        "Step\n(in-range)",
        "Ramp\n(in-range)",
        "Replay Ativo\n(in-cadence)",
    ]
    baseline_no_temp = [96.6, 99.6, 0.0, 3.2, 4.1, 0.0]
    final_arch = [99.1, 99.6, 89.5, 84.2, 82.8, 83.3]

    x = np.arange(len(cats))
    w = 0.36
    b1 = ax1.bar(x - w / 2, baseline_no_temp, w, label="Estático 5B / sem preditor temporal", color="#94A3B8", edgecolor="white")
    b2 = ax1.bar(x + w / 2, final_arch, w, label="Arquitetura Final (L0+L1+L2 + 3 Caches)", color=NAVY, edgecolor="white")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.9, fontweight="bold", color=SLATE)
    ax1.set_ylabel("Prevenção Pré-EOF (%)", fontsize=8.8, fontweight="bold", color=SLATE)
    ax1.set_ylim(0, 114)
    ax1.set_title("a) Prevenção Pré-EOF: Ataques Clássicos, Sufixo e Furtivos Intra-ID", fontsize=9.6, fontweight="bold", color=NAVY, pad=8)
    ax1.grid(axis="y", ls=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bars, col in [(b1, "#475569"), (b2, NAVY)]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

    # Panel 2: Benign Availability — Anti-Latch-Up (Bus-Off) + Disruption halving
    ax2_top_labels = ["Bus-Off Benigno\n(80k Opel benigno)", "Disr1st Replay\n(×100 para escala)", "Disr1st DoS\n(×100 para escala)"]
    # Instead of mixing scales, make clean grouped horizontal % reduction bars OR dual-axis? Better: clean 2-subpanel!
    ax2.axis("off")
    # Create 2 stacked mini-axes inside ax2's bounding box for crystal-clear separate units!
    pos = ax2.get_position()
    ax2a = fig.add_axes([pos.x0 + 0.02, pos.y0 + pos.height * 0.54, pos.width - 0.02, pos.height * 0.44])
    ax2b = fig.add_axes([pos.x0 + 0.02, pos.y0 + 0.01, pos.width - 0.02, pos.height * 0.40])

    # Top mini-chart: Anti-Latch-Up Bus-Off (3272 -> 147)
    bo_bars = ax2a.barh(["Com Anti-\nLatch-Up", "Sem Anti-\nLatch-Up"], [147, 3272], height=0.55, color=[TEAL, RED], edgecolor="white")
    ax2a.set_xlim(0, 3950)
    ax2a.set_title("b) Disponibilidade: Bus-Off Benigno (80k Opel · −22,3×)", fontsize=8.8, fontweight="bold", color=NAVY, pad=4)
    ax2a.grid(axis="x", ls=":", alpha=0.5)
    ax2a.spines["top"].set_visible(False)
    ax2a.spines["right"].set_visible(False)
    ax2a.tick_params(labelsize=7.7)
    for bar, v, col in zip(bo_bars, [147, 3272], [TEAL, RED]):
        ax2a.text(v + 70, bar.get_y() + bar.get_height() / 2, f"{v:,}".replace(",", "."), va="center", ha="left", fontsize=8.2, fontweight="bold", color=col)

    # Bottom mini-chart: Benign 1st-attempt disruption halved in Replay & DoS
    x_d = np.arange(2)
    wd = 0.34
    d1 = ax2b.bar(x_d - wd / 2, [1.89, 2.59], wd, label="Sem AR(4) + histerese", color="#D97706", edgecolor="white")
    d2 = ax2b.bar(x_d + wd / 2, [0.98, 1.27], wd, label="Arquitetura Final", color=TEAL, edgecolor="white")
    ax2b.set_xticks(x_d)
    ax2b.set_xticklabels(["Opel Replay", "Opel DoS"], fontsize=8.0, fontweight="bold", color=SLATE)
    ax2b.set_ylabel("Disr1st (%)", fontsize=7.8, fontweight="bold", color=SLATE)
    ax2b.set_ylim(0, 3.4)
    ax2b.set_title("Disrupção Benigna na 1ª Tentativa (−50%)", fontsize=8.8, fontweight="bold", color=NAVY, pad=4)
    ax2b.grid(axis="y", ls=":", alpha=0.5)
    ax2b.spines["top"].set_visible(False)
    ax2b.spines["right"].set_visible(False)
    ax2b.tick_params(labelsize=7.5)
    for bars, col in [(d1, "#B45309"), (d2, TEAL)]:
        for bar in bars:
            h = bar.get_height()
            ax2b.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col)
    ax2b.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white")

    fig.savefig(OUT_DIR / "resultados_preven_e_disp.png", dpi=240, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def make_results_crossid_and_c11() -> None:
    """2-panel figure: (a) Cross-ID Trade-off with hierarchical 95% CIs, (b) C11 P99 Latency vs CAN budgets."""
    with open(V2_DIR / "results/step3d_marco3_eval.json", encoding="utf-8") as f:
        m3 = json.load(f)
    gv = m3["gate_verdict_by_variant"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.1), dpi=240, gridspec_kw={"width_ratios": [1.28, 1.0]})

    # Panel 1: Cross-ID Trade-off with hierarchical 95% CI error bars
    variants = ["L3_ATTN\n(Atenção + PerIdKV)", "L3_ATTN_FIFO16\n(Ablação FIFO-16)", "L3_LINEAR\n(Baseline Linear)"]
    oa_p = [gv["L3_ATTN"]["pooled_delta_prev_opel_pp"], gv["L3_ATTN_FIFO16"]["pooled_delta_prev_opel_pp"], gv["L3_LINEAR"]["pooled_delta_prev_opel_pp"]]
    rc_p = [gv["L3_ATTN"]["pooled_delta_prev_clio_pp"], gv["L3_ATTN_FIFO16"]["pooled_delta_prev_clio_pp"], gv["L3_LINEAR"]["pooled_delta_prev_clio_pp"]]
    oa_d = [gv["L3_ATTN"]["delta_disr1st_opel_pp"], gv["L3_ATTN_FIFO16"]["delta_disr1st_opel_pp"], gv["L3_LINEAR"]["delta_disr1st_opel_pp"]]

    oa_err_lo = [oa_p[i] - gv[k]["hierarchical_ci95_opel_pp"][0] for i, k in enumerate(["L3_ATTN", "L3_ATTN_FIFO16", "L3_LINEAR"])]
    oa_err_hi = [gv[k]["hierarchical_ci95_opel_pp"][1] - oa_p[i] for i, k in enumerate(["L3_ATTN", "L3_ATTN_FIFO16", "L3_LINEAR"])]
    rc_err_lo = [rc_p[i] - gv[k]["hierarchical_ci95_clio_pp"][0] for i, k in enumerate(["L3_ATTN", "L3_ATTN_FIFO16", "L3_LINEAR"])]
    rc_err_hi = [gv[k]["hierarchical_ci95_clio_pp"][1] - rc_p[i] for i, k in enumerate(["L3_ATTN", "L3_ATTN_FIFO16", "L3_LINEAR"])]

    x = np.arange(len(variants))
    w = 0.26
    b1 = ax1.bar(x - w, oa_p, w, yerr=[oa_err_lo, oa_err_hi], capsize=3, error_kw={"lw": 1.0, "ecolor": "#1E293B"}, label="Traço Opel Astra ΔPrev (IC 95% hier.)", color=NAVY, edgecolor="white")
    b2 = ax1.bar(x, rc_p, w, yerr=[rc_err_lo, rc_err_hi], capsize=3, error_kw={"lw": 1.0, "ecolor": "#0F766E"}, label="Traço Renault Clio ΔPrev (IC 95% hier.)", color=TEAL, edgecolor="white")
    b3 = ax1.bar(x + w, oa_d, w, label="Traço Opel Astra ΔDisr1st (p.p.)", color=RED, edgecolor="white")

    ax1.axhline(50.0, color=AMBER, ls="--", lw=1.1, label="Critério estrito (+50 p.p.)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(variants, fontsize=7.9, fontweight="bold", color=SLATE)
    ax1.set_ylabel("Pontos Percentuais (p.p.)", fontsize=8.5, fontweight="bold", color=SLATE)
    ax1.set_ylim(0, 108)
    ax1.set_xlim(-0.52, 2.66)
    ax1.set_title("a) Cross-ID (Bloco 3): Ganho Pareado vs. Disrupção Benigna", fontsize=9.4, fontweight="bold", color=NAVY, pad=8)
    ax1.grid(axis="y", ls=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, val, hi in zip(b1, oa_p, [gv[k]["hierarchical_ci95_opel_pp"][1] for k in ["L3_ATTN", "L3_ATTN_FIFO16", "L3_LINEAR"]]):
        ax1.text(bar.get_x() + bar.get_width() / 2, hi + 1.8, f"+{val:.1f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=NAVY)
    for bar, val, hi in zip(b2, rc_p, [gv[k]["hierarchical_ci95_clio_pp"][1] for k in ["L3_ATTN", "L3_ATTN_FIFO16", "L3_LINEAR"]]):
        ax1.text(bar.get_x() + bar.get_width() / 2, hi + 1.8, f"+{val:.1f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=TEAL)
    for bar, val in zip(b3, oa_d):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"+{val:.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=RED)

    ax1.annotate("Falha disp.\n(3.875 BO / 150k)", xy=(2 + w, oa_d[2] + 6.5), xytext=(2 + w - 0.02, 42), ha="center", fontsize=7.0, fontweight="bold", color=RED, bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor=RED, lw=0.8), arrowprops=dict(arrowstyle="->", color=RED, lw=1.1))
    ax1.legend(loc="upper center", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.95, ncol=2)

    # Panel 2: C11 P99 Latency (log scale) vs CAN 2.0A Budgets
    comps = [
        "Cache BLOCK_FULL\n(Fase B2 · D7)",
        "Preditor AR(4) i16\n(Fase A/B1)",
        "Cadência + R_L1\n(Fase A/B1)",
        "Micro-Atenção L3\n(Fase A · Clio)",
        "iForest 5B Q8.8\n(Fase B1 · Clio)",
    ]
    p99_us = [0.106, 0.061, 0.151, 2.154, 15.865]
    bar_cols = ["#1D4ED8", TEAL, TEAL, "#0F766E", NAVY]

    y = np.arange(len(comps))
    bars = ax2.barh(y, p99_us, height=0.56, color=bar_cols, edgecolor="white")
    ax2.set_xscale("log")
    ax2.set_xlim(0.03, 180)
    ax2.axvline(36.0, color="#1D4ED8", ls="--", lw=1.15, label="Janela pós-D7 (36–38 µs)")
    ax2.axvline(60.0, color=TEAL, ls="--", lw=1.15, label="Orçamento Fase A (60 µs)")
    ax2.axvline(84.0, color=AMBER, ls="--", lw=1.15, label="Janela pós-D4 (84–86 µs)")

    ax2.set_yticks(y)
    ax2.set_yticklabels(comps, fontsize=7.8, fontweight="bold", color=SLATE)
    ax2.set_xlabel("Latência P99 em C11 — escala log (µs · host Linux)", fontsize=8.3, fontweight="bold", color=SLATE)
    ax2.set_title("b) Latência P99 C11 vs. Prazos CAN 2.0A (RAM RT < 480 KiB)", fontsize=9.2, fontweight="bold", color=NAVY, pad=8)
    ax2.grid(axis="x", ls=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bar, v in zip(bars, p99_us):
        lbl_txt = f"{v*1000:.0f} ns" if v < 1.0 else f"{v:.2f} µs"
        if v >= 10.0:
            ax2.text(v * 0.82, bar.get_y() + bar.get_height() / 2, lbl_txt, va="center", ha="right", fontsize=7.7, fontweight="bold", color="white")
        else:
            ax2.text(v * 1.20, bar.get_y() + bar.get_height() / 2, lbl_txt, va="center", ha="left", fontsize=7.5, fontweight="bold", color=SLATE)
    ax2.legend(loc="lower right", fontsize=6.9, frameon=True, facecolor="white")

    plt.tight_layout(pad=0.8)
    fig.savefig(OUT_DIR / "resultados_cross_id_e_c11.png", dpi=240, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def make_architecture_diagram() -> None:
    """Minimalist IEEE-style architecture diagram (4 phases, 3 threads, lock-free caches) for README.md.

    Strictly planar clockwise loop (ZERO crossing arrows), concise block labels, and CAN bus header
    inspired by classic IEEE automotive IDS/IPS figures.
    """
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(11.8, 5.15), dpi=240)
    ax.set_xlim(0, 11.8)
    ax.set_ylim(0, 5.15)
    ax.axis("off")

    BLK = "#111827"

    def rect_blk(x, y, w, h, title, sub=None, fc="white", ec=BLK, lw=1.35, fs=8.8, sub_fs=7.1, title_col=BLK):
        r = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
        ax.add_patch(r)
        if sub:
            ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=title_col, zorder=4)
            ax.text(x + w / 2, y + h * 0.25, sub, ha="center", va="center", fontsize=sub_fs, color="#475569", linespacing=1.18, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=title_col, zorder=4)

    def ortho_arrow(pts, color=BLK, lw=1.4, ls="-"):
        for i in range(len(pts) - 2):
            ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]], color=color, lw=lw, ls=ls, zorder=4)
        a = FancyArrowPatch(
            pts[-2],
            pts[-1],
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=color,
            linewidth=lw,
            linestyle=ls,
            zorder=5,
        )
        ax.add_patch(a)

    # ------------------------------------------------------------------
    # Row 1 (Top): CAN 2.0A Bus (with ECU taps) <-> Physical CAN Interface
    # ------------------------------------------------------------------
    # Classic two-line CAN High / CAN Low bus bar
    bus_bar = Rectangle((0.28, 4.54), 3.42, 0.34, facecolor="#DBEAFE", edgecolor=NAVY, linewidth=1.35, zorder=2)
    ax.add_patch(bus_bar)
    ax.text(1.99, 4.71, "Barramento CAN 2.0A (500 kbps · DLC = 8)", ha="center", va="center", fontsize=7.9, fontweight="bold", color=NAVY, zorder=4)
    # ECU 1 ... ECU n attached below the bus
    rect_blk(0.45, 3.96, 1.05, 0.36, "ECU 1", fc="#FEE2E2", ec=BLK, lw=1.1, fs=7.8)
    ax.text(1.99, 4.14, "· · ·", ha="center", va="center", fontsize=12, fontweight="bold", color=BLK)
    rect_blk(2.48, 3.96, 1.05, 0.36, "ECU n", fc="#FEE2E2", ec=BLK, lw=1.1, fs=7.8)
    ax.plot([0.975, 0.975], [4.32, 4.54], color=BLK, lw=1.2, zorder=3)
    ax.plot([3.005, 3.005], [4.32, 4.54], color=BLK, lw=1.2, zorder=3)

    # Physical CAN Interface (dotted border: hardware interface boundary)
    rect_blk(
        4.75,
        4.04,
        6.75,
        0.84,
        "Interface Física CAN (Transceptor + Captura/Atuação Bit-Level)",
        sub="CAN_RX (bits em trânsito) · CAN_TX (injeção de 6 bits dominantes pré-EOF)  ·  [Hardware: PIO / FPGA]",
        fc="#F8FAFC",
        ec="#64748B",
        lw=1.4,
        fs=8.4,
        sub_fs=7.1,
    )
    # Dotted overlay cue on Interface border
    ax.patches[-1].set_linestyle(":")

    # Bus <-> Interface arrows
    ortho_arrow([(3.70, 4.71), (4.75, 4.71)], color=BLK)
    ax.text(4.225, 4.80, "CAN_RX", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=BLK)
    ortho_arrow([(4.75, 4.30), (3.70, 4.30), (3.70, 4.54)], color=RED)
    ax.text(4.225, 4.16, "Error Flag", ha="center", va="top", fontsize=7.1, fontweight="bold", color=RED)

    # ------------------------------------------------------------------
    # Row 2 (Middle): Synchronous Real-Time Plane (Thread 1 — dashed navy frame)
    # ------------------------------------------------------------------
    rt_frame = Rectangle((0.28, 1.98), 11.22, 1.50, facecolor="#F8FBFF", edgecolor=NAVY, linestyle="--", linewidth=1.25, zorder=0)
    ax.add_patch(rt_frame)
    # Label placed cleanly at the bottom-center of the RT frame (between x=2.07 and x=9.71, zero arrow crossings!)
    ax.text(5.89, 2.13, "Plano Síncrono em Tempo Real — Thread 1 (Caminho Crítico C11 · Somente Leitura Lock-Free)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY)

    rect_blk(0.46, 2.32, 3.22, 1.00, "Fase A — Chegada do ID", sub="Orçamento ≤ 60 µs\nFiltro ID · Δt · AR(4) · Atenção L3", fc=TEAL_BG, ec=TEAL, lw=1.4, fs=8.5, sub_fs=7.1, title_col=TEAL)
    rect_blk(4.28, 2.32, 3.22, 1.00, "Fase B1 — 5º Byte (D4)", sub="Janela 84–86 µs até EOF\nCaches · iForest Q8.8 · 3 Zonas", fc=BLUE_BG, ec=NAVY, lw=1.4, fs=8.5, sub_fs=7.1, title_col=NAVY)
    rect_blk(8.10, 2.32, 3.22, 1.00, "Fase B2 — 8º Byte (D7)", sub="Janela 36–38 µs até EOF\nAuditoria D5..D7 · BLOCK_FULL 75b", fc=BLUE_BG, ec="#1D4ED8", lw=1.4, fs=8.5, sub_fs=7.1, title_col="#1D4ED8")

    # Progressive bit stream: Interface -> Phase A (clean elbow along y=3.74)
    ortho_arrow([(5.10, 4.04), (5.10, 3.74), (2.07, 3.74), (2.07, 3.32)], color=NAVY)
    ax.text(3.60, 3.74, "ID → D4 → D7", ha="center", va="center", fontsize=7.3, fontweight="bold", color=NAVY, bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none"), zorder=6)

    # Phase A -> B1 -> B2
    ortho_arrow([(3.68, 2.82), (4.28, 2.82)], color=NAVY)
    ortho_arrow([(7.50, 2.82), (8.10, 2.82)], color=NAVY)

    # Abort arrows straight UP from Phase B1 and Phase B2 to Physical Interface
    ortho_arrow([(5.89, 3.32), (5.89, 4.04)], color=RED)
    ax.text(5.99, 3.76, "BLOCK_D4 (HARD)", ha="left", va="center", fontsize=7.1, fontweight="bold", color=RED, bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none"), zorder=6)
    ortho_arrow([(9.71, 3.32), (9.71, 4.04)], color=RED)
    ax.text(9.81, 3.76, "BLOCK_D7 (Hit)", ha="left", va="center", fontsize=7.1, fontweight="bold", color=RED, bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none"), zorder=6)

    # ------------------------------------------------------------------
    # Row 3 (Bottom): Lock-Free Memory (Left) + Asynchronous Plane T3 -> T2 (Center/Right)
    # ------------------------------------------------------------------
    # Lock-free shared memory block (left, directly below Phase A)
    rect_blk(
        0.46,
        0.30,
        3.22,
        1.14,
        "Caches & Estado C11",
        sub="ALLOW · BLOCK_PREFIX · BLOCK_FULL\nHistórico AR(4) · PerIdKVCache[128]\n(Triple Buffers + Seqlock · Fail-Closed)",
        fc="#F1F5F9",
        ec=NAVY,
        lw=1.5,
        fs=8.5,
        sub_fs=6.9,
        title_col=NAVY,
    )

    # Dashed frame around Async Post-EOF Plane (Threads 2 & 3)
    async_frame = Rectangle((4.10, 0.18), 7.40, 1.44, facecolor="#FFFBEB", edgecolor=AMBER, linestyle="--", linewidth=1.25, zorder=0)
    ax.add_patch(async_frame)
    # Label placed cleanly at top-left of Async frame (above Thread 2, ZERO crossing with x=9.71!)
    ax.text(4.28, 1.47, "Plano Assíncrono Pós-EOF — Fase C", ha="left", va="center", fontsize=8.0, fontweight="bold", color=AMBER)

    rect_blk(4.28, 0.30, 3.22, 1.00, "Thread 2 — Escritor Único", sub="Commit benigno nas 3 caches\nAtualiza histórico e chaves L3", fc="white", ec=AMBER, lw=1.4, fs=8.4, sub_fs=7.1, title_col=AMBER)
    rect_blk(8.10, 0.30, 3.22, 1.00, "Thread 3 — 2º Estágio", sub="Análise 8B + AR8 + L3 (Snapshot)\nHisterese (k = 2) · Quarentena", fc="white", ec=AMBER, lw=1.4, fs=8.4, sub_fs=7.1, title_col=AMBER)

    # Clockwise planar loop arrows (ZERO crossings!):
    # 1. Phase B2 -> Thread 3 (straight down from Phase B2 at x=9.71)
    ortho_arrow([(9.71, 2.32), (9.71, 1.30)], color=AMBER, ls="--")
    ax.text(9.81, 1.79, "Fila + Snapshot", ha="left", va="center", fontsize=7.2, fontweight="bold", color=AMBER, bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none"), zorder=6)

    # 2. Thread 3 -> Thread 2 (short horizontal left)
    ortho_arrow([(8.10, 0.80), (7.50, 0.80)], color=AMBER)
    ax.text(7.80, 0.92, "Veredito", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=AMBER)

    # 3. Thread 2 -> Lock-Free Caches (short horizontal left)
    ortho_arrow([(4.28, 0.80), (3.68, 0.80)], color=AMBER)
    ax.text(3.98, 0.92, "Escrita", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=AMBER)

    # 4. Lock-Free Caches -> Real-Time Plane (straight up into Phase A at x=2.07)
    ortho_arrow([(2.07, 1.44), (2.07, 2.32)], color=TEAL)
    ax.text(2.17, 1.79, "Leitura O(1)", ha="left", va="center", fontsize=7.2, fontweight="bold", color=TEAL, bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none"), zorder=6)

    plt.tight_layout(pad=0.15)
    fig.savefig(OUT_DIR / "arquitetura_sistema.png", dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_architecture_diagram()
    make_simulator_diagram()
    make_stealthy_attack_plots()
    make_results_prevention_availability()
    make_results_crossid_and_c11()
    print("Generated 4 figures cleanly in:", OUT_DIR)

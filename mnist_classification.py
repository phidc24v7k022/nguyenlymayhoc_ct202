"""
=============================================================
  PHÂN LOẠI CHỮ SỐ VIẾT TAY (MNIST-style)
  So sánh: kNN | Decision Tree | Naive Bayes | Logistic Regression
  Đại học Cần Thơ – Nguyên lý Máy học
=============================================================
"""

import warnings, os, time
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as mpatches
from scipy.ndimage import zoom

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("="*62)
print("   PHÂN LOẠI CHỮ SỐ VIẾT TAY – Nguyên lý Máy học (CTU)")
print("="*62)

# ── 1. TẢI DỮ LIỆU ──────────────────────────────────────
print("\n[1/5] Tải dữ liệu chữ số viết tay...")

USE_FULL_MNIST = False
try:
    from sklearn.datasets import fetch_openml
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto', data_home='/tmp')
    X_raw = mnist.data.astype(np.float32)
    y_raw = mnist.target.astype(int)
    IMG_SIZE = 28
    USE_FULL_MNIST = True
    print("    MNIST 28x28 (70,000 mau)")
except Exception:
    digits = load_digits()
    scale = 28 / 8
    imgs_up = np.array([zoom(digits.images[i], scale, order=3) for i in range(len(digits.images))])
    X_raw = imgs_up.reshape(-1, 28*28).astype(np.float32)
    y_raw = digits.target.astype(int)
    IMG_SIZE = 28
    print("    sklearn Digits upscale 8x8->28x28 (1,797 mau)")
    print("    (fallback vi MNIST offline khong kha dung)")

X_imgs = X_raw.reshape(-1, IMG_SIZE, IMG_SIZE)
print(f"    So mau: {len(X_raw):,}  |  Dac trung: {X_raw.shape[1]}")

# ── 2. CHIA & CHUAN HOA ──────────────────────────────────
print("\n[2/5] Chia du lieu 80/20 & StandardScaler...")
X_tr_r, X_te_r, y_train, y_test, img_tr, img_te = train_test_split(
    X_raw, y_raw, X_imgs, test_size=0.20, random_state=42, stratify=y_raw)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_tr_r)
X_test  = scaler.transform(X_te_r)
print(f"    Train: {len(X_train):,}  |  Test: {len(X_test):,}")

# ── 3. HUAN LUYEN ────────────────────────────────────────
models_def = {
    "kNN (k=5)":           KNeighborsClassifier(n_neighbors=5),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Naive Bayes":         GaussianNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
}

results, preds_all = {}, {}

print("\n[3/5] Huan luyen & Danh gia:")
for name, model in models_def.items():
    t0 = time.time()
    print(f"  > {name:<22}", end='', flush=True)
    model.fit(X_train, y_train)
    t_tr = time.time() - t0
    t1 = time.time()
    y_pred = model.predict(X_test)
    t_pr = time.time() - t1
    acc = accuracy_score(y_test, y_pred)
    cm  = confusion_matrix(y_test, y_pred)
    cr  = classification_report(y_test, y_pred, output_dict=True,
                                 target_names=[str(i) for i in range(10)])
    results[name]   = {'acc': acc, 'cm': cm, 'cr': cr, 'ttr': t_tr, 'tpr': t_pr}
    preds_all[name] = y_pred
    print(f" Acc={acc*100:.2f}%  train={t_tr:.2f}s  pred={t_pr:.3f}s")

# ── 4. BAO CAO ───────────────────────────────────────────
print("\n[4/5] Bao cao phan loai:")
for name in results:
    print(f"\n--- {name} | Accuracy: {results[name]['acc']*100:.2f}% ---")
    print(classification_report(y_test, preds_all[name],
                                  target_names=[str(i) for i in range(10)], digits=3))

# ── 5. TRUC QUAN HOA ────────────────────────────────────
print("[5/5] Tao bieu do...")
COLORS = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63']
NAMES  = list(results.keys())
ACCS   = [results[n]['acc']*100 for n in NAMES]
os.makedirs('/mnt/user-data/outputs', exist_ok=True)

# FIG 1: Accuracy bar
fig1, ax1 = plt.subplots(figsize=(11, 6))
fig1.patch.set_facecolor('#F0F4F8')
ax1.set_facecolor('#FAFBFC')
bars = ax1.bar(NAMES, ACCS, color=COLORS, width=0.5, edgecolor='white', linewidth=2, zorder=3)
for bar, acc in zip(bars, ACCS):
    ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
             f'{acc:.2f}%', ha='center', va='bottom', fontsize=14, fontweight='bold')
ymin = max(0, min(ACCS)-10)
ax1.set_ylim(ymin, 110)
ax1.set_ylabel('Do chinh xac (%)', fontsize=13)
ax1.set_title('So sanh Do chinh xac – Bon Mo hinh Phan loai\nDai hoc Can Tho | Nguyen ly May hoc',
              fontsize=14, fontweight='bold', pad=12)
ax1.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
ax1.set_axisbelow(True)
ax1.spines[['top','right']].set_visible(False)
best_i = int(np.argmax(ACCS))
ax1.annotate('* Tot nhat', xy=(best_i, ACCS[best_i]+0.5),
             xytext=(best_i+0.3, ACCS[best_i]+5), fontsize=10, color='#D32F2F', fontweight='bold',
             arrowprops=dict(arrowstyle='->', color='#D32F2F'))
plt.tight_layout()
fig1.savefig('/mnt/user-data/outputs/01_accuracy_comparison.png', dpi=150, bbox_inches='tight')
plt.close(fig1)
print("  OK: 01_accuracy_comparison.png")

# FIG 2: Confusion matrices
fig2, axes2 = plt.subplots(2, 2, figsize=(17, 14))
fig2.patch.set_facecolor('#F0F4F8')
fig2.suptitle('Ma tran Nham lan – Bon Mo hinh Phan loai Chu so Viet tay',
              fontsize=16, fontweight='bold', y=1.01)
cmap_b = LinearSegmentedColormap.from_list('ctu', ['#E3F2FD', '#0D47A1'])
for ax, name, color in zip(axes2.ravel(), NAMES, COLORS):
    cm = results[name]['cm']
    im = ax.imshow(cm, cmap=cmap_b, interpolation='nearest')
    ax.set_title(f'{name}  |  Acc: {results[name]["acc"]*100:.2f}%',
                 fontsize=12, fontweight='bold', color=color, pad=8)
    ticks = np.arange(10)
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels(ticks, fontsize=9); ax.set_yticklabels(ticks, fontsize=9)
    ax.set_xlabel('Nhan Du doan', fontsize=10); ax.set_ylabel('Nhan Thuc te', fontsize=10)
    thresh = cm.max() / 2.0
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i,j]), ha='center', va='center', fontsize=7,
                    fontweight='bold' if i==j else 'normal',
                    color='white' if cm[i,j] > thresh else '#1a1a2e')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout(pad=2.5)
fig2.savefig('/mnt/user-data/outputs/02_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close(fig2)
print("  OK: 02_confusion_matrices.png")

# FIG 3: 20 predictions grid
N = 20
np.random.seed(7)
si   = np.random.choice(len(X_test), N, replace=False)
Xsh  = X_test[si]
Xshimg = img_te[si]
ytr  = y_test[si]

fig3 = plt.figure(figsize=(24, 15))
fig3.patch.set_facecolor('#111827')
fig3.suptitle('Ket qua Du doan tren 20 Mau Kiem tra  |  P=Du doan  T=Thuc te',
              fontsize=16, fontweight='bold', color='white', y=1.005)
outer = gridspec.GridSpec(4, 1, hspace=0.6, figure=fig3)

for ri, (name, color) in enumerate(zip(NAMES, COLORS)):
    inner = gridspec.GridSpecFromSubplotSpec(1, N, subplot_spec=outer[ri], wspace=0.06)
    yps   = models_def[name].predict(Xsh)
    axl   = fig3.add_subplot(outer[ri])
    axl.set_facecolor('#111827'); axl.set_axis_off()
    axl.text(-0.012, 0.5, f"{name}\n{results[name]['acc']*100:.1f}%",
             transform=axl.transAxes, fontsize=9, fontweight='bold', color=color,
             rotation=90, va='center', ha='right', multialignment='center')
    for ci in range(N):
        ax = fig3.add_subplot(inner[ci])
        ax.imshow(Xshimg[ci], cmap='gray', interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        pred, true = int(yps[ci]), int(ytr[ci])
        ok = pred == true
        bc = '#00E676' if ok else '#FF1744'
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(bc); sp.set_linewidth(2.8)
        ax.set_title(f'P:{pred}', fontsize=8, color=bc, fontweight='bold', pad=2)
        if ri == 0:
            ax.set_xlabel(f'T:{true}', fontsize=7.5, color='#9CA3AF', labelpad=2)

p1 = mpatches.Patch(color='#00E676', label='Du doan dung')
p2 = mpatches.Patch(color='#FF1744', label='Du doan sai')
fig3.legend(handles=[p1,p2], loc='lower center', ncol=2, fontsize=12,
            facecolor='#1F2937', edgecolor='#374151', labelcolor='white',
            bbox_to_anchor=(0.5, -0.025))
plt.savefig('/mnt/user-data/outputs/03_predictions_grid.png',
            dpi=150, bbox_inches='tight', facecolor='#111827')
plt.close(fig3)
print("  OK: 03_predictions_grid.png")

# FIG 4: F1 per class
fig4, axes4 = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
fig4.patch.set_facecolor('#F0F4F8')
fig4.suptitle('F1-Score theo tung Chu so (0-9) | Bon Mo hinh', fontsize=15, fontweight='bold')
digs = [str(i) for i in range(10)]
for ax, name, color in zip(axes4.ravel(), NAMES, COLORS):
    f1s = [results[name]['cr'][d]['f1-score'] for d in digs]
    bs  = ax.bar(digs, f1s, color=color, alpha=0.85, edgecolor='white', linewidth=1.2, zorder=3)
    ax.set_title(name, fontsize=12, fontweight='bold', color=color)
    ax.set_xlabel('Chu so', fontsize=10); ax.set_ylabel('F1-Score', fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.yaxis.grid(True, linestyle='--', alpha=0.4, zorder=0); ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    for b, f in zip(bs, f1s):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.02,
                f'{f:.2f}', ha='center', fontsize=8, fontweight='bold')
plt.tight_layout(pad=2.5)
fig4.savefig('/mnt/user-data/outputs/04_f1_per_class.png', dpi=150, bbox_inches='tight')
plt.close(fig4)
print("  OK: 04_f1_per_class.png")

# FIG 5: Training time
fig5, (ax5a, ax5b) = plt.subplots(1, 2, figsize=(12, 5))
fig5.patch.set_facecolor('#F0F4F8')
fig5.suptitle('Thoi gian Huan luyen & Du doan', fontsize=14, fontweight='bold')
ttr = [results[n]['ttr'] for n in NAMES]
tpr = [results[n]['tpr'] for n in NAMES]
for ax, vals, title in [(ax5a, ttr, 'Huan luyen (s)'), (ax5b, tpr, 'Du doan (s)')]:
    bs = ax.barh(NAMES, vals, color=COLORS, edgecolor='white', height=0.5)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.xaxis.grid(True, linestyle='--', alpha=0.5); ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    for b, v in zip(bs, vals):
        ax.text(v + max(vals)*0.01, b.get_y()+b.get_height()/2,
                f'{v:.3f}s', va='center', fontsize=9, fontweight='bold')
plt.tight_layout()
fig5.savefig('/mnt/user-data/outputs/05_training_time.png', dpi=150, bbox_inches='tight')
plt.close(fig5)
print("  OK: 05_training_time.png")

# TONG KET
best = max(results, key=lambda n: results[n]['acc'])
print("\n" + "="*62)
print("   TONG KET")
print("="*62)
print(f"  {'Mo hinh':<24} {'Accuracy':>10} {'Train':>8} {'Pred':>8}")
print("  " + "-"*52)
for name in sorted(results, key=lambda n: -results[n]['acc']):
    r = results[name]
    star = " *" if name == best else ""
    print(f"  {name:<24} {r['acc']*100:>9.2f}% {r['ttr']:>7.2f}s {r['tpr']:>7.3f}s{star}")
print(f"\n  Dataset: {'MNIST 28x28' if USE_FULL_MNIST else 'sklearn Digits (upscale 8->28px)'}")
print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")
print("  Files da xuat: 01 den 05 trong outputs/")
print("="*62)

# =============================================================================
# British Airways Reviews — Aspect-Based XAI Analysis (Local / CPU Edition)
# =============================================================================
#
# Architecture (local-friendly, runs on 8 GB CPU in minutes):
#   Sections 1–3 : Data cleaning, EDA, NLTK preprocessing
#   Section  4   : TF-IDF (ngram 1-2, 5k features) + LogisticRegression per aspect
#   Section  5   : LIME  — LimeTextExplainer on LR predict_fn
#   Section  6   : SHAP  — LinearExplainer (exact) on TF-IDF + LR
#   Section  7   : Attention — lightweight PyTorch embedding + MultiheadAttention
#                  (6 learnable aspect queries, no transformers dependency)
#   Section  8   : Summary CSV + scatter plots
#
# NOTE: The Colab notebook (ba_xai_analysis.ipynb) uses RoBERTa + BiLSTM.
#
# Install:
#   pip install pandas numpy matplotlib seaborn scikit-learn nltk lime shap
#   pip install torch --index-url https://download.pytorch.org/whl/cpu
#
# =============================================================================

import os, sys, re, time, traceback, warnings
warnings.filterwarnings('ignore')
os.environ['KMP_DUPLICATE_LIB_OK']   = 'TRUE'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['OMP_NUM_THREADS']        = '1'
os.environ['MKL_NUM_THREADS']        = '1'
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    torch.manual_seed(42)
    torch.set_num_threads(1)
    TORCH_AVAILABLE = True
    print("[OK] PyTorch:", torch.__version__)
except ImportError:
    TORCH_AVAILABLE = False
    print("[WARN] PyTorch not installed — Section 7 will be skipped.")

try:
    from lime.lime_text import LimeTextExplainer
    LIME_AVAILABLE = True
    print("[OK] LIME available")
except ImportError:
    LIME_AVAILABLE = False
    print("[WARN] lime not installed — Section 5 will be skipped.")

try:
    import shap
    SHAP_AVAILABLE = True
    print("[OK] SHAP:", shap.__version__)
except ImportError:
    SHAP_AVAILABLE = False
    print("[WARN] shap not installed — Section 6 will be skipped.")

try:
    import nltk
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    print("[WARN] nltk not installed — using basic tokenisation.")

# ── Global constants ──────────────────────────────────────────────────────────
_BASE     = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(_BASE, 'data', 'BA_AirlineReviews.csv')
OUT_DIR   = os.path.join(_BASE, 'outputs')
RANDOM_STATE = 42

ASPECTS = [
    'SeatComfort', 'CabinStaffService', 'Food&Beverages',
    'InflightEntertainment', 'ValueForMoney', 'Wifi&Connectivity'
]

np.random.seed(RANDOM_STATE)

# =============================================================================
# SECTION 1: DATA LOADING & CLEANING
# =============================================================================

def section1_load_and_clean():
    print("\n" + "="*70)
    print("SECTION 1: DATA LOADING & CLEANING")
    print("="*70)
    t0 = time.time()

    df = pd.read_csv(DATA_PATH, index_col=0)
    print(f"Initial shape: {df.shape}")
    print("\nMissing value counts:")
    print(df.isnull().sum().to_string())

    df = df.dropna(subset=['ReviewBody'])
    print(f"\nShape after dropping null ReviewBody: {df.shape}")

    df['OverallRating'] = pd.to_numeric(df['OverallRating'], errors='coerce')
    df = df.dropna(subset=['OverallRating'])
    df['OverallRating'] = df['OverallRating'].astype(int)

    for col in ASPECTS + ['GroundService']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    def _to_bool(v):
        if isinstance(v, bool): return v
        return str(v).strip().lower() == 'true'
    df['VerifiedReview'] = df['VerifiedReview'].apply(_to_bool)

    df['Recommended'] = (
        df['Recommended'].astype(str).str.strip().str.lower()
        .map({'yes': 1, 'no': 0})
    )

    def clean_text(text):
        if pd.isna(text): return ''
        text = re.sub(r'http\S+|www\S+', '', str(text))
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        return re.sub(r'\s+', ' ', text).lower().strip()

    df['ReviewBody_clean']   = df['ReviewBody'].apply(clean_text)
    df['ReviewHeader_clean'] = df['ReviewHeader'].apply(clean_text)
    df['full_text'] = (df['ReviewHeader_clean'] + ' ' + df['ReviewBody_clean']).str.strip()

    def to_sentiment(r):
        if r >= 7: return 'positive'
        if r >= 4: return 'neutral'
        return 'negative'
    df['sentiment']        = df['OverallRating'].apply(to_sentiment)
    df['binary_sentiment'] = (df['OverallRating'] >= 7).astype(int)

    for asp in ASPECTS:
        if asp in df.columns:
            df[f'{asp}_label'] = df[asp].apply(
                lambda x: 'good' if pd.notna(x) and x >= 4
                          else ('poor' if pd.notna(x) else np.nan)
            )

    before = len(df)
    df = df.drop_duplicates(subset=['ReviewBody'])
    print(f"\nDropped {before - len(df)} duplicate rows. Final shape: {df.shape}")
    print("\nSentiment distribution:")
    print(df['sentiment'].value_counts().to_string())
    print(f"\n[TIMING] Section 1: {time.time()-t0:.1f}s")
    return df


# =============================================================================
# SECTION 2: EXPLORATORY DATA ANALYSIS
# =============================================================================

def section2_eda(df):
    print("\n" + "="*70)
    print("SECTION 2: EXPLORATORY DATA ANALYSIS")
    print("="*70)
    t0 = time.time()

    fig = plt.figure(figsize=(24, 44))
    fig.suptitle('British Airways Reviews — EDA', fontsize=16, fontweight='bold', y=0.995)
    gs = gridspec.GridSpec(8, 3, figure=fig, hspace=0.55, wspace=0.4)

    ax = fig.add_subplot(gs[0, 0])
    vc = df['OverallRating'].value_counts().sort_index()
    ax.bar(vc.index, vc.values, color='steelblue', edgecolor='white')
    ax.set_title('Overall Rating Distribution', fontweight='bold')
    ax.set_xlabel('Rating (1–10)'); ax.set_ylabel('Count')
    ax.set_xticks(range(1, 11))
    for x, y in zip(vc.index, vc.values):
        ax.text(x, y + 2, str(y), ha='center', fontsize=8)

    ax = fig.add_subplot(gs[0, 1])
    sent_vc = df['sentiment'].value_counts()
    colours = {'positive': '#2ecc71', 'neutral': '#f39c12', 'negative': '#e74c3c'}
    bars = ax.bar(sent_vc.index, sent_vc.values,
                  color=[colours.get(s, 'gray') for s in sent_vc.index], edgecolor='white')
    ax.set_title('Sentiment Distribution', fontweight='bold')
    ax.set_xlabel('Sentiment'); ax.set_ylabel('Count')
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+2,
                str(int(b.get_height())), ha='center', fontsize=9)

    positions = [(1,0),(1,1),(1,2),(2,0),(2,1),(2,2),(3,0)]
    all_asp_cols = [c for c in ASPECTS + ['GroundService'] if c in df.columns]
    for i, asp in enumerate(all_asp_cols[:7]):
        r, c = positions[i]
        ax = fig.add_subplot(gs[r, c])
        vc_a = df[asp].dropna().value_counts().sort_index()
        ax.bar(vc_a.index, vc_a.values, color='teal', edgecolor='white', alpha=0.8)
        ax.set_title(f'{asp}', fontweight='bold', fontsize=9)
        ax.set_xlabel('Rating (1–5)'); ax.set_ylabel('Count')
        ax.set_xticks([1,2,3,4,5])

    ax = fig.add_subplot(gs[3, 1:])
    corr_cols = [c for c in ASPECTS + ['GroundService', 'OverallRating'] if c in df.columns]
    corr = df[corr_cols].corr()
    sns.heatmap(corr, ax=ax, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, linewidths=0.5, annot_kws={'size': 7})
    ax.set_title('Aspect Ratings Correlation Heatmap', fontweight='bold')
    ax.tick_params(axis='x', rotation=40, labelsize=7)
    ax.tick_params(axis='y', rotation=0, labelsize=7)

    ax = fig.add_subplot(gs[4, :2])
    if 'TypeOfTraveller' in df.columns and 'Recommended' in df.columns:
        rec = df.groupby('TypeOfTraveller')['Recommended'].mean().sort_values(ascending=False) * 100
        bars = ax.bar(rec.index, rec.values, color='mediumseagreen', edgecolor='white')
        ax.set_title('% Recommended by Traveller Type', fontweight='bold')
        ax.set_xlabel('Traveller Type'); ax.set_ylabel('% Recommended')
        ax.set_ylim(0, 105)
        ax.tick_params(axis='x', rotation=20, labelsize=9)
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+1,
                    f'{b.get_height():.1f}%', ha='center', fontsize=9)

    def top_words(texts, n=30):
        words = []
        for t in texts:
            words += [w for w in str(t).split() if len(w) > 3]
        return Counter(words).most_common(n)

    pos_wds = top_words(df[df['sentiment']=='positive']['ReviewBody_clean'], 30)
    neg_wds = top_words(df[df['sentiment']=='negative']['ReviewBody_clean'], 30)

    ax = fig.add_subplot(gs[5:7, :])
    pw, pc = zip(*pos_wds) if pos_wds else ([], [])
    nw, nc = zip(*neg_wds) if neg_wds else ([], [])
    x = np.arange(30); w = 0.38
    ax.bar(x - w/2, pc, w, label='Positive', color='#2ecc71', alpha=0.8)
    ax.bar(x + w/2, nc, w, label='Negative', color='#e74c3c', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(pw, rotation=45, ha='right', fontsize=7)
    ax.set_title('Top 30 Word Frequencies: Positive vs Negative Reviews', fontweight='bold')
    ax.set_ylabel('Frequency'); ax.legend()

    ax = fig.add_subplot(gs[7, :])
    neg_sorted = sorted(zip(nw, nc), key=lambda x: x[1], reverse=True)
    if neg_sorted:
        nw2, nc2 = zip(*neg_sorted)
        ax.barh(range(len(nw2)), nc2, color='#e74c3c', alpha=0.8)
        ax.set_yticks(range(len(nw2))); ax.set_yticklabels(nw2, fontsize=8)
        ax.invert_yaxis()
        ax.set_title('Top 30 Words in Negative Reviews (horizontal)', fontweight='bold')
        ax.set_xlabel('Frequency')

    out = os.path.join(OUT_DIR, 'ba_eda_plots.png')
    plt.savefig(out, dpi=90, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"EDA plots saved → {out}")
    print(f"[TIMING] Section 2: {time.time()-t0:.1f}s")


# =============================================================================
# SECTION 3: TEXT FEATURE ENGINEERING (NLTK preprocessing)
# =============================================================================

def section3_feature_engineering(df):
    print("\n" + "="*70)
    print("SECTION 3: TEXT FEATURE ENGINEERING")
    print("="*70)
    t0 = time.time()

    if not NLTK_AVAILABLE:
        print("[WARN] NLTK unavailable — using raw full_text as processed_text.")
        df['processed_text'] = df['full_text']
        return df

    for resource in ['punkt', 'punkt_tab', 'stopwords', 'wordnet',
                     'averaged_perceptron_tagger', 'omw-1.4']:
        try: nltk.download(resource, quiet=True)
        except Exception: pass

    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize

    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()

    def preprocess_text(text):
        if pd.isna(text) or str(text).strip() == '': return ''
        try:
            tokens = word_tokenize(str(text).lower())
        except Exception:
            tokens = str(text).lower().split()
        return ' '.join(
            lemmatizer.lemmatize(t)
            for t in tokens
            if t.isalpha() and t not in stop_words and len(t) > 2
        )

    print("Lemmatising text (may take 30–60 s)…")
    df['processed_text'] = df['full_text'].apply(preprocess_text)
    print(f"Done. Sample: {df['processed_text'].iloc[0][:120]}")
    print(f"[TIMING] Section 3: {time.time()-t0:.1f}s")
    return df


# =============================================================================
# SECTION 4: TF-IDF + LOGISTIC REGRESSION (per aspect)
# =============================================================================

def section4_train_tfidf_models(df):
    print("\n" + "="*70)
    print("SECTION 4: TF-IDF + LOGISTIC REGRESSION (per aspect)")
    print("="*70)
    t0 = time.time()

    text_col = 'processed_text' if 'processed_text' in df.columns else 'full_text'

    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
        min_df=3
    )

    models_dict = {}

    def _train_one(name, texts, labels):
        print(f"\n--- Training [{name}] ---")
        unique, cnts = np.unique(labels, return_counts=True)
        if len(unique) < 2:
            print("  Skip: only one class.")
            return None

        X_tr, X_te, y_tr, y_te = train_test_split(
            texts, labels, test_size=0.2,
            stratify=labels, random_state=RANDOM_STATE
        )
        print(f"  Train={len(X_tr)}, Test={len(X_te)}, "
              f"classes={dict(zip(unique.tolist(), cnts.tolist()))}")

        pipe = Pipeline([
            ('tfidf', TfidfVectorizer(
                ngram_range=(1, 2), max_features=5000,
                sublinear_tf=True, min_df=2)),
            ('lr', LogisticRegression(
                C=1.0, max_iter=1000,
                class_weight='balanced',
                random_state=RANDOM_STATE,
                solver='lbfgs'))
        ])
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_te)
        f1    = f1_score(y_te, preds, average='weighted', zero_division=0)
        print(f"  Test F1 (weighted): {f1:.3f}")
        print(classification_report(y_te, preds, zero_division=0))

        return {
            'pipeline': pipe,
            'tfidf':    pipe.named_steps['tfidf'],
            'lr':       pipe.named_steps['lr'],
            'X_train':  list(X_tr),
            'X_test':   list(X_te),
            'y_train':  y_tr,
            'y_test':   y_te,
            'n_train':  len(X_tr),
            'best_f1':  f1,
        }

    # Per-aspect models
    for asp in ASPECTS:
        if asp not in df.columns:
            print(f"  [{asp}] column missing — skip.")
            continue
        df_a = df.dropna(subset=[asp, text_col]).copy()
        df_a = df_a[df_a[text_col].str.strip() != '']
        if len(df_a) < 60:
            print(f"  [{asp}] only {len(df_a)} rows — skip.")
            continue
        labels = (df_a[asp] >= 4).astype(int).values
        res = _train_one(asp, df_a[text_col].tolist(), labels)
        if res:
            models_dict[asp] = res

    # Overall sentiment model
    df_s = df.dropna(subset=['binary_sentiment', text_col]).copy()
    df_s = df_s[df_s[text_col].str.strip() != '']
    res_s = _train_one('OverallSentiment',
                        df_s[text_col].tolist(),
                        df_s['binary_sentiment'].astype(int).values)
    if res_s:
        models_dict['OverallSentiment'] = res_s

    print(f"\nTrained {len(models_dict)} models: {list(models_dict.keys())}")
    print(f"[TIMING] Section 4: {time.time()-t0:.1f}s")
    return models_dict


# =============================================================================
# SECTION 5: LIME EXPLANATIONS (Aspect-Level)
# =============================================================================

def section5_lime(models_dict):
    print("\n" + "="*70)
    print("SECTION 5: LIME EXPLANATIONS (Aspect-Level)")
    print("="*70)
    t0 = time.time()

    if not LIME_AVAILABLE:
        print("[WARN] LIME not installed. Skipping.")
        return
    if not models_dict:
        print("[WARN] No trained models. Skipping.")
        return

    try:
        aspect_keys = [k for k in ASPECTS if k in models_dict]
        if not aspect_keys:
            print("[WARN] No aspect models available.")
            return

        n_asp = len(aspect_keys)
        n_ex  = 3
        fig, axes = plt.subplots(n_asp, n_ex, figsize=(7*n_ex, 4.5*n_asp))
        if n_asp == 1: axes = axes.reshape(1, -1)
        fig.suptitle('LIME Explanations — TF-IDF + LogReg Aspect Models',
                     fontsize=14, fontweight='bold')

        print("\n{:<25} {:<22} {:<44} {:<44}".format(
            'Aspect', 'Example', 'Top words → good', 'Top words → poor'))
        print("-"*135)

        for row_idx, asp in enumerate(aspect_keys):
            m    = models_dict[asp]
            pipe = m['pipeline']
            X_te = m['X_test']

            def make_predict_fn(pipe_):
                def predict_fn(texts):
                    return pipe_.predict_proba(texts)
                return predict_fn

            predict_fn = make_predict_fn(pipe)
            probs_all  = predict_fn(X_te[:200])
            prob_good  = probs_all[:, 1]

            ci_pos = int(np.argmax(prob_good))
            ci_neg = int(np.argmin(prob_good))
            ci_unc = int(np.argmin(np.abs(prob_good - 0.5)))
            examples = [(ci_pos, 'confident_positive'),
                        (ci_neg, 'confident_negative'),
                        (ci_unc, 'uncertain')]

            explainer = LimeTextExplainer(
                class_names=['poor', 'good'],
                random_state=RANDOM_STATE
            )

            for col_idx, (ex_i, ex_lbl) in enumerate(examples):
                text = X_te[ex_i]
                if not text.strip(): continue
                try:
                    exp = explainer.explain_instance(
                        text, predict_fn,
                        num_features=10, num_samples=500, labels=[0, 1]
                    )
                    feats_good = [(w, s) for w, s in exp.as_list(label=1) if s > 0][:5]
                    feats_poor = [(w, s) for w, s in exp.as_list(label=0) if s > 0][:5]
                    good_str = ', '.join(w for w, _ in feats_good)
                    poor_str = ', '.join(w for w, _ in feats_poor)
                    print("{:<25} {:<22} {:<44} {:<44}".format(
                        asp[:24], ex_lbl[:21], good_str[:43], poor_str[:43]))

                    ax = axes[row_idx, col_idx]
                    all_f = exp.as_list(label=1)
                    if all_f:
                        words  = [f[0] for f in all_f]
                        scores = [f[1] for f in all_f]
                        colors = ['green' if s > 0 else 'red' for s in scores]
                        ax.barh(range(len(words)), scores, color=colors, alpha=0.75)
                        ax.set_yticks(range(len(words)))
                        ax.set_yticklabels(words, fontsize=7)
                        ax.axvline(0, color='black', lw=0.7)
                        ax.set_title(
                            f'{asp[:14]} | {ex_lbl[:16]}\nP(good)={prob_good[ex_i]:.2f}',
                            fontsize=7, fontweight='bold')
                        ax.set_xlabel('LIME weight', fontsize=7)
                except Exception as e:
                    print(f"  LIME failed [{asp}][{ex_lbl}]: {e}")

        plt.tight_layout()
        out = os.path.join(OUT_DIR, 'ba_lime_plots.png')
        plt.savefig(out, dpi=80, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"\nLIME plots saved → {out}")

    except Exception as e:
        print(f"ERROR Section 5 (LIME): {e}")
        traceback.print_exc()

    print(f"[TIMING] Section 5: {time.time()-t0:.1f}s")


# =============================================================================
# SECTION 6: SHAP EXPLANATIONS (LinearExplainer on TF-IDF + LR)
# =============================================================================

def section6_shap(models_dict):
    """
    SHAP for TF-IDF + LogisticRegression via direct coefficient method.
    For a linear model: shap_i = coef[class=1] * x_i  (mean-centred).
    Mathematically identical to shap.LinearExplainer but uses no C extensions
    — avoids segfaults on macOS Intel.
    """
    print("\n" + "="*70)
    print("SECTION 6: SHAP EXPLANATIONS (coefficient-based, linear model)")
    print("="*70)
    t0 = time.time()

    if not models_dict:
        print("[WARN] No trained models. Skipping.")
        return {}

    shap_word_data = {}

    try:
        aspect_keys = [k for k in ASPECTS if k in models_dict]
        if not aspect_keys:
            print("[WARN] No aspect models.")
            return {}

        n_asp = len(aspect_keys)
        fig, axes = plt.subplots(n_asp, 1, figsize=(13, 5*n_asp))
        if n_asp == 1: axes = [axes]
        fig.suptitle('SHAP Global Feature Importance — TF-IDF + LogReg\n'
                     '(SHAP value = coef × feature, mean-centred over test set)',
                     fontsize=13, fontweight='bold')

        for idx, asp in enumerate(aspect_keys):
            print(f"\n--- SHAP [{asp}] ---")
            m     = models_dict[asp]
            tfidf = m['tfidf']
            lr    = m['lr']
            X_te  = m['X_test'][:100]

            feat_names = np.array(tfidf.get_feature_names_out())

            # TF-IDF matrix for test samples: (N, vocab)
            X_mat = tfidf.transform(X_te).toarray()

            # Mean-centre each feature (standard SHAP background assumption)
            X_mean = X_mat.mean(axis=0, keepdims=True)
            X_cent = X_mat - X_mean

            # coef_ shape: (1, vocab) for binary LR  →  class=1 coefficients
            coef = lr.coef_[0] if lr.coef_.shape[0] == 1 else lr.coef_[1]

            # SHAP values per sample per feature: (N, vocab)
            sv = X_cent * coef[np.newaxis, :]

            mean_signed = sv.mean(axis=0)          # (vocab,)
            mean_abs    = np.abs(sv).mean(axis=0)  # (vocab,)

            top300_idx = np.argsort(mean_abs)[-300:][::-1]
            shap_word_data[asp] = {
                feat_names[i]: float(mean_abs[i]) for i in top300_idx
            }

            top20_idx   = np.argsort(mean_abs)[-20:][::-1]
            top20_words = feat_names[top20_idx].tolist()
            top20_vals  = mean_abs[top20_idx].tolist()
            top20_signs = mean_signed[top20_idx].tolist()
            bar_colors  = ['#2ecc71' if s > 0 else '#e74c3c' for s in top20_signs]

            ax = axes[idx]
            ax.barh(range(len(top20_words)), top20_vals, color=bar_colors, alpha=0.8)
            ax.set_yticks(range(len(top20_words)))
            ax.set_yticklabels(top20_words, fontsize=8)
            ax.invert_yaxis()
            ax.set_title(
                f'{asp} — Top 20 Features by Mean |SHAP|\n'
                f'(green = pushes toward good, red = toward poor)',
                fontweight='bold', fontsize=9)
            ax.set_xlabel('Mean |SHAP value|')

            print(f"  Top 15 SHAP features for [{asp}]:")
            for w, v, s in zip(top20_words[:15], top20_vals[:15], top20_signs[:15]):
                print(f"    {w:<25} {v:.5f}  [{'+ good' if s > 0 else '+ poor'}]")

        plt.tight_layout()
        out = os.path.join(OUT_DIR, 'ba_shap_plots.png')
        plt.savefig(out, dpi=80, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"\nSHAP plots saved → {out}")

        _cross_aspect_heatmap(shap_word_data, aspect_keys)

    except Exception as e:
        print(f"ERROR Section 6 (SHAP): {e}")
        traceback.print_exc()
        shap_word_data = {}

    print(f"[TIMING] Section 6: {time.time()-t0:.1f}s")
    return shap_word_data


def _cross_aspect_heatmap(shap_word_data, aspect_keys):
    valid = [a for a in aspect_keys if shap_word_data.get(a)]
    if not valid: return

    total_imp = Counter()
    for asp in valid:
        for w, v in shap_word_data[asp].items():
            total_imp[w] += v
    top50 = [w for w, _ in total_imp.most_common(50)]

    matrix = np.zeros((len(top50), len(valid)))
    for j, asp in enumerate(valid):
        for i, w in enumerate(top50):
            matrix[i, j] = shap_word_data[asp].get(w, 0)

    fig, ax = plt.subplots(figsize=(max(10, len(valid)*1.8), max(16, len(top50)*0.38)))
    sns.heatmap(matrix,
                xticklabels=[a[:14] for a in valid],
                yticklabels=top50,
                cmap='YlOrRd', ax=ax, linewidths=0.3, annot=False)
    ax.set_title('Cross-Aspect SHAP Impact Heatmap (Top 50 Words)',
                 fontweight='bold', fontsize=12)
    ax.set_xlabel('Aspect'); ax.set_ylabel('Word / bigram')
    ax.tick_params(axis='x', rotation=30, labelsize=8)
    ax.tick_params(axis='y', labelsize=6)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, 'ba_shap_crossaspect_heatmap.png')
    plt.savefig(out, dpi=80, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Cross-aspect SHAP heatmap saved → {out}")


# =============================================================================
# SECTION 7: LIGHTWEIGHT ATTENTION MODEL + VISUALISATION
# =============================================================================

# ── Vocabulary builder ────────────────────────────────────────────────────────
class SimpleVocab:
    def __init__(self, max_vocab=8000, min_freq=2):
        self.max_vocab = max_vocab
        self.min_freq  = min_freq
        self.w2i = {'<PAD>': 0, '<UNK>': 1}
        self.i2w = ['<PAD>', '<UNK>']

    def build(self, texts):
        counts = Counter()
        for t in texts:
            counts.update(str(t).lower().split())
        for w, c in counts.most_common(self.max_vocab - 2):
            if c < self.min_freq: break
            if w not in self.w2i:
                self.w2i[w] = len(self.i2w)
                self.i2w.append(w)
        print(f"  Vocabulary size: {len(self.w2i)}")

    def encode(self, text, max_len=64):
        tokens = str(text).lower().split()[:max_len]
        ids    = [self.w2i.get(t, 1) for t in tokens]
        ids   += [0] * (max_len - len(ids))
        return ids, tokens[:max_len]


# ── Attention dataset ─────────────────────────────────────────────────────────
class AttentionDataset(Dataset if TORCH_AVAILABLE else object):
    def __init__(self, texts, labels, vocab, max_len=64):
        self.data = [
            (torch.tensor(vocab.encode(t, max_len)[0], dtype=torch.long),
             torch.tensor(l, dtype=torch.long))
            for t, l in zip(texts, labels)
        ]
    def __len__(self):  return len(self.data)
    def __getitem__(self, i): return self.data[i]


# ── Aspect-query attention classifier ────────────────────────────────────────
class AspectAttentionClassifier(nn.Module if TORCH_AVAILABLE else object):
    """
    Lightweight PyTorch model (no transformers):
      Embedding → MultiheadAttention with 6 learnable aspect queries
      → Concat → Linear → num_classes
    """
    def __init__(self, vocab_size, embed_dim=128, num_heads=4,
                 hidden_dim=256, num_classes=2, num_aspects=6, dropout=0.3):
        super().__init__()
        self.embedding     = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.aspect_queries = nn.Parameter(torch.randn(num_aspects, embed_dim))
        self.attention     = nn.MultiheadAttention(embed_dim, num_heads,
                                                    batch_first=True, dropout=dropout)
        self.layer_norm    = nn.LayerNorm(embed_dim)
        self.dropout       = nn.Dropout(dropout)
        self.fc            = nn.Linear(embed_dim * num_aspects, hidden_dim)
        self.act           = nn.GELU()
        self.out           = nn.Linear(hidden_dim, num_classes)
        self.num_aspects   = num_aspects

    def forward(self, x, return_attention=False):
        emb = self.embedding(x)                                      # (B, T, E)
        B   = x.size(0)
        Q   = self.aspect_queries.unsqueeze(0).expand(B, -1, -1)     # (B, A, E)
        attn_out, attn_w = self.attention(Q, emb, emb)               # (B,A,E), (B,A,T)
        attn_out = self.layer_norm(attn_out)
        pooled   = attn_out.reshape(B, -1)                           # (B, A*E)
        x_out    = self.act(self.fc(self.dropout(pooled)))
        logits   = self.out(x_out)
        if return_attention:
            return logits, attn_w
        return logits


def section7_attention_viz(df, models_dict):
    print("\n" + "="*70)
    print("SECTION 7: ATTENTION WEIGHT VISUALISATION")
    print("="*70)
    t0 = time.time()

    if not TORCH_AVAILABLE:
        print("[WARN] PyTorch unavailable. Skipping.")
        return

    text_col = 'processed_text' if 'processed_text' in df.columns else 'full_text'

    # Use overall sentiment data for the attention model
    df_s = df.dropna(subset=['binary_sentiment']).copy()
    df_s = df_s[df_s[text_col].str.strip() != '']
    texts  = df_s[text_col].tolist()
    labels = df_s['binary_sentiment'].astype(int).tolist()

    X_tr, X_te, y_tr, y_te = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=RANDOM_STATE
    )
    print(f"  Attention model — Train={len(X_tr)}, Test={len(X_te)}")

    # Build vocab
    vocab = SimpleVocab(max_vocab=8000, min_freq=2)
    vocab.build(X_tr)

    MAX_LEN = 64
    BATCH   = 32
    EPOCHS  = 5
    device  = torch.device('cpu')

    tr_ds = AttentionDataset(X_tr, y_tr, vocab, MAX_LEN)
    te_ds = AttentionDataset(X_te, y_te, vocab, MAX_LEN)
    tr_ld = DataLoader(tr_ds, batch_size=BATCH, shuffle=True,  num_workers=0)
    te_ld = DataLoader(te_ds, batch_size=BATCH, shuffle=False, num_workers=0)

    # Compute class weights
    from sklearn.utils.class_weight import compute_class_weight
    cw = compute_class_weight('balanced', classes=np.unique(y_tr), y=y_tr)
    class_weights = torch.tensor(cw, dtype=torch.float)

    model = AspectAttentionClassifier(
        vocab_size=len(vocab.w2i), embed_dim=128,
        num_heads=4, hidden_dim=256,
        num_classes=2, num_aspects=len(ASPECTS), dropout=0.3
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    print("  Training lightweight attention model…")
    for epoch in range(1, EPOCHS+1):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for ids, lbls in tr_ld:
            ids, lbls = ids.to(device), lbls.to(device)
            optimizer.zero_grad()
            logits = model(ids)
            loss   = criterion(logits, lbls)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            correct    += (logits.argmax(1) == lbls).sum().item()
            total      += len(lbls)

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for ids, lbls in te_ld:
                ids, lbls = ids.to(device), lbls.to(device)
                preds = model(ids).argmax(1)
                val_correct += (preds == lbls).sum().item()
                val_total   += len(lbls)
        print(f"  Ep {epoch}/{EPOCHS} | loss={total_loss/len(tr_ld):.3f} "
              f"tr_acc={correct/total:.3f} val_acc={val_correct/val_total:.3f}")

    # ── Collect attention data for all examples first, then plot ──────────────
    model.eval()
    N_SHOW = 5
    pos_idx  = [i for i, y in enumerate(y_te) if y == 1][:2]
    neg_idx  = [i for i, y in enumerate(y_te) if y == 0][:2]
    mid_idx  = [len(X_te)//2]
    show_idx = (pos_idx + neg_idx + mid_idx)[:N_SHOW]

    examples_data = []
    for ex_idx in show_idx:
        text  = X_te[ex_idx]
        label = y_te[ex_idx]
        ids_, tokens = vocab.encode(text, MAX_LEN)
        ids_t = torch.tensor([ids_], dtype=torch.long)
        with torch.no_grad():
            logits, attn_w = model(ids_t, return_attention=True)
            pred = logits.argmax(1).item()
        attn_np = attn_w[0].detach().numpy().copy()
        examples_data.append((text, label, pred, tokens, attn_np))

    # Print text summary
    for ex_num, (text, label, pred, tokens, attn_np) in enumerate(examples_data):
        n_real    = min(len(tokens), MAX_LEN)
        real_tok  = tokens[:n_real]
        attn_real = attn_np[:len(ASPECTS), :n_real]
        print(f"\n  Example {ex_num+1} | True={'pos' if label==1 else 'neg'} "
              f"| Pred={'pos' if pred==1 else 'neg'}")
        print(f"  Text: {text[:120]}…")
        for ai, asp_name in enumerate(ASPECTS):
            if ai >= attn_real.shape[0]: break
            top_i = np.argsort(attn_real[ai])[-8:][::-1]
            pairs = ', '.join(
                f"{real_tok[ti]}({attn_real[ai,ti]:.3f})"
                for ti in top_i if ti < len(real_tok)
            )
            print(f"    [{asp_name:<22}] → {pairs[:100]}")

    # Save one small figure per example, then stitch into one image
    img_paths = []
    for ex_num, (text, label, pred, tokens, attn_np) in enumerate(examples_data):
        n_real    = min(len(tokens), MAX_LEN)
        real_tok  = tokens[:n_real]
        attn_real = attn_np[:len(ASPECTS), :n_real]

        n_display   = min(20, n_real)
        max_per_tok = attn_real.max(axis=0)
        top_tok_idx = sorted(np.argsort(max_per_tok)[-n_display:])
        display_tok = [real_tok[i] for i in top_tok_idx if i < len(real_tok)]
        display_mat = attn_real[:, [i for i in top_tok_idx if i < len(real_tok)]]

        fig_e, ax = plt.subplots(figsize=(16, 3.5))
        im = ax.imshow(display_mat, aspect='auto', cmap='Blues', interpolation='nearest')
        ax.set_yticks(range(len(ASPECTS)))
        ax.set_yticklabels([a[:18] for a in ASPECTS], fontsize=8)
        ax.set_xticks(range(len(display_tok)))
        ax.set_xticklabels(display_tok, rotation=45, ha='right', fontsize=7)
        ax.set_title(
            f"Example {ex_num+1}: True={'pos' if label==1 else 'neg'} | "
            f"Pred={'pos' if pred==1 else 'neg'} | {text[:90]}…",
            fontsize=7, fontweight='bold'
        )
        fig_e.colorbar(im, ax=ax, shrink=0.8, label='Attention')
        plt.tight_layout()
        p = os.path.join(OUT_DIR, f'_attn_ex{ex_num+1}.png')
        plt.savefig(p, dpi=80, facecolor='white')
        plt.close(fig_e)
        img_paths.append(p)

    # Stitch individual PNGs into one output file
    try:
        from PIL import Image
        imgs   = [Image.open(p) for p in img_paths]
        widths = [im.width  for im in imgs]
        heights= [im.height for im in imgs]
        combined = Image.new('RGB', (max(widths), sum(heights)), 'white')
        y_off = 0
        for im in imgs:
            combined.paste(im, (0, y_off))
            y_off += im.height
        out = os.path.join(OUT_DIR, 'ba_attention_plots.png')
        combined.save(out)
        for p in img_paths:
            os.remove(p)
        print(f"\nAttention plots saved → {out}")
    except ImportError:
        # PIL not available — just keep the individual files
        out = img_paths[0]
        print(f"\nAttention plots saved as individual files (PIL not available for stitching)")
        print(f"  Files: {img_paths}")
    print(f"[TIMING] Section 7: {time.time()-t0:.1f}s")


# =============================================================================
# SECTION 8: CROSS-ASPECT INSIGHT SUMMARY
# =============================================================================

def section8_summary(df, models_dict, shap_word_data):
    print("\n" + "="*70)
    print("SECTION 8: CROSS-ASPECT INSIGHT SUMMARY")
    print("="*70)
    t0 = time.time()

    rows = []
    for asp in ASPECTS:
        if asp not in models_dict:
            continue
        m     = models_dict[asp]
        pipe  = m['pipeline']
        y_tr  = m['y_train']
        y_te  = m['y_test']
        X_te  = m['X_test']

        n_good = int((np.array(y_tr) == 1).sum())
        n_poor = int((np.array(y_tr) == 0).sum())
        pct_g  = 100 * n_good / (n_good + n_poor) if (n_good + n_poor) > 0 else 0

        preds = pipe.predict(X_te)
        f1    = f1_score(y_te, preds, average='weighted', zero_division=0)

        asp_shap = shap_word_data.get(asp, {})
        sorted_shap = sorted(asp_shap.items(), key=lambda x: x[1], reverse=True)
        top10 = [w for w, _ in sorted_shap[:10]]

        rows.append({
            'Aspect':            asp,
            'N_Train':           m['n_train'],
            'Pct_Good':          f'{pct_g:.1f}%',
            'Pct_Poor':          f'{100-pct_g:.1f}%',
            'Test_F1':           f'{f1:.3f}',
            'Top5_Words_byImpact': ', '.join(top10[:5]),
        })

    summary_df = pd.DataFrame(rows)
    print("\nAspect Summary Table:")
    pd.set_option('display.max_colwidth', 60)
    print(summary_df.to_string(index=False))

    out_csv = os.path.join(OUT_DIR, 'ba_aspect_summary.csv')
    summary_df.to_csv(out_csv, index=False)
    print(f"\nSummary CSV saved → {out_csv}")

    # Scatter: OverallRating vs each aspect, coloured by Recommended
    n_cols  = 3
    n_rows  = (len(ASPECTS) + n_cols - 1) // n_cols
    fig_sc, axes_sc = plt.subplots(n_rows, n_cols, figsize=(7*n_cols, 5*n_rows))
    axes_flat = axes_sc.flatten() if hasattr(axes_sc, 'flatten') else [axes_sc]
    fig_sc.suptitle('Overall Rating vs Aspect Ratings (coloured by Recommended)',
                    fontsize=14, fontweight='bold')

    cmap = {1: '#2ecc71', 0: '#e74c3c'}
    for i, asp in enumerate(ASPECTS):
        if asp not in df.columns: continue
        ax    = axes_flat[i]
        df_pl = df[[asp, 'OverallRating', 'Recommended']].dropna().copy()
        for rv, grp in df_pl.groupby('Recommended'):
            lbl = 'Recommended' if rv == 1 else 'Not Recommended'
            ax.scatter(grp[asp]  + np.random.uniform(-0.15, 0.15, len(grp)),
                       grp['OverallRating'] + np.random.uniform(-0.15, 0.15, len(grp)),
                       c=cmap.get(int(rv), 'gray'), alpha=0.25, s=8, label=lbl)
        ax.set_xlabel(f'{asp} (1–5)', fontsize=9)
        ax.set_ylabel('Overall Rating (1–10)', fontsize=9)
        ax.set_title(f'Overall vs {asp}', fontweight='bold', fontsize=9)
        ax.legend(fontsize=7, markerscale=2)
        ax.set_xticks([1,2,3,4,5])

    for j in range(i+1, len(axes_flat)):
        axes_flat[j].set_visible(False)

    plt.tight_layout()
    out_sc = os.path.join(OUT_DIR, 'ba_rating_scatter.png')
    plt.savefig(out_sc, dpi=80, bbox_inches='tight', facecolor='white')
    plt.close(fig_sc)
    print(f"Rating scatter plot saved → {out_sc}")
    print(f"[TIMING] Section 8: {time.time()-t0:.1f}s")
    return summary_df


# =============================================================================
# SECTION 9: MAIN EXECUTION
# =============================================================================

def main():
    total_start = time.time()
    print("="*70)
    print("British Airways Reviews — Aspect-Based XAI Analysis")
    print("="*70)
    print(f"Dataset : {DATA_PATH}")
    print(f"Output  : {OUT_DIR}")

    df = section1_load_and_clean()
    section2_eda(df)
    df = section3_feature_engineering(df)

    models_dict = {}
    try:
        models_dict = section4_train_tfidf_models(df)
    except Exception as e:
        print(f"[ERROR] Section 4 failed: {e}"); traceback.print_exc()

    try:
        section5_lime(models_dict)
    except Exception as e:
        print(f"[WARN] Section 5 (LIME) failed: {e}")

    shap_word_data = {}
    try:
        shap_word_data = section6_shap(models_dict)
    except Exception as e:
        print(f"[WARN] Section 6 (SHAP) failed: {e}")

    try:
        section7_attention_viz(df, models_dict)
    except Exception as e:
        print(f"[WARN] Section 7 (Attention) failed: {e}")

    try:
        section8_summary(df, models_dict, shap_word_data)
    except Exception as e:
        print(f"[WARN] Section 8 (Summary) failed: {e}")

    print("\n" + "="*70)
    print(f"ANALYSIS COMPLETE — Total time: {time.time()-total_start:.1f}s "
          f"({(time.time()-total_start)/60:.1f} min)")
    print("="*70)
    output_files = [
        'ba_eda_plots.png', 'ba_lime_plots.png', 'ba_shap_plots.png',
        'ba_shap_crossaspect_heatmap.png', 'ba_attention_plots.png',
        'ba_aspect_summary.csv', 'ba_rating_scatter.png',
    ]
    print("\nOutput files:")
    for f in output_files:
        full   = os.path.join(OUT_DIR, f)
        status = 'EXISTS' if os.path.exists(full) else 'NOT CREATED'
        print(f"  [{status}] {full}")


if __name__ == '__main__':
    main()

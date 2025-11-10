# eqPre_v4.py
"""
Optimized version: LightGBM + Improved MLP (AdamW + LayerNorm + GELU)
Final output: blended_w0.72_submission.csv
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

# LightGBM
import lightgbm as lgb
from lightgbm import early_stopping, log_evaluation

# Imbalanced data tool
from imblearn.over_sampling import SMOTE

# PyTorch for MLP
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

########################
# Data loading & feature engineering
########################
def load_data(train_path='train.csv', test_path='test.csv'):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df

def feature_engineering(df, is_train=True):
    # Basic columns expected in data
    df = df.copy()
    for col in ['magnitude', 'depth', 'cdi', 'mmi', 'sig']:
        if col not in df.columns:
            df[col] = 0.0
    # Handle inf/nan
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    # Fill missing values
    df['magnitude'] = df['magnitude'].fillna(df['magnitude'].median())
    df['depth'] = df['depth'].fillna(df['depth'].median())
    df['cdi'] = df['cdi'].fillna(0)
    df['mmi'] = df['mmi'].fillna(0)
    df['sig'] = df['sig'].fillna(0)

    # Derived numerical features
    df['mag_depth_interact'] = df['magnitude'] * df['depth']
    df['mag_div_depth'] = df['magnitude'] / (df['depth'] + 1e-6)
    df['sig_log1p'] = np.log1p(np.clip(df['sig'], 0, None))
    df['mmi_div_depth'] = df['mmi'] / (df['depth'] + 1e-6)
    df['cdi_sig_product'] = df['cdi'] * df['sig']
    df['mag_plus_mmi'] = df['magnitude'] + df['mmi']
    # Quantile binning (for tree models)
    df['mag_bin'] = pd.qcut(df['magnitude'].rank(method='first'), q=4, labels=False).astype(int)
    return df

########################
# Improved MLP definition
########################
class ImprovedMLP(nn.Module):
    def __init__(self, input_dim, hidden_sizes=[128, 64], num_classes=4, dropout=0.4):
        super(ImprovedMLP, self).__init__()
        layers = []
        in_dim = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

def train_mlp_fold(X_tr, y_tr, X_val, y_val, num_classes, device,
                   epochs=120, batch_size=64, lr=1e-3, weight_decay=1e-4, patience=15):
    """Train one fold of the MLP with early stopping"""
    sm = SMOTE(random_state=RANDOM_STATE)
    X_tr_res, y_tr_res = sm.fit_resample(X_tr, y_tr)

    train_ds = TensorDataset(torch.tensor(X_tr_res, dtype=torch.float32),
                             torch.tensor(y_tr_res, dtype=torch.long))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                           torch.tensor(y_val, dtype=torch.long))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    model = ImprovedMLP(input_dim=X_tr.shape[1], hidden_sizes=[256, 128, 64],
                        num_classes=num_classes, dropout=0.5)
    model.to(device)

    try:
        class_weights = compute_class_weight('balanced', classes=np.arange(num_classes), y=y_tr_res)
        class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    except Exception:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    best_val_loss = 1e9
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                loss = criterion(out, yb)
                val_loss += loss.item() * xb.size(0)
        val_loss /= len(val_loader.dataset)

        scheduler.step(val_loss)

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = model.state_dict()
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model

def predict_mlp_proba(model, X, device, batch_size=256):
    """Return class probability predictions for MLP"""
    model.eval()
    preds = []
    ds = DataLoader(TensorDataset(torch.tensor(X, dtype=torch.float32)),
                    batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for (xb,) in ds:
            xb = xb.to(device)
            out = model(xb)
            proba = torch.softmax(out, dim=1).cpu().numpy()
            preds.append(proba)
    return np.vstack(preds)

########################
# Main training pipeline
########################
def main(train_path='train.csv', test_path='test.csv', n_splits=5):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device:", device)

    train_df, test_df = load_data(train_path, test_path)
    assert 'label' in train_df.columns, "The training set must contain a 'label' column"
    y = train_df['label'].values
    classes = np.unique(y)
    num_classes = len(classes)
    print("Number of classes:", num_classes, "Class distribution:\n", pd.Series(y).value_counts())

    # Feature engineering
    train_fe = feature_engineering(train_df, is_train=True)
    test_fe = feature_engineering(test_df, is_train=False)

    feature_cols = [c for c in train_fe.columns if c not in ['id', 'label']]
    print("Number of features used:", len(feature_cols))

    X = train_fe[feature_cols].values
    X_test = test_fe[feature_cols].values

    scaler = StandardScaler()
    X_scaled_for_mlp = scaler.fit_transform(X)
    X_test_scaled_for_mlp = scaler.transform(X_test)
    X_lgb = X.copy()
    X_test_lgb = X_test.copy()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    # Initialize out-of-fold and test predictions
    oof_preds_lgb = np.zeros((X.shape[0], num_classes))
    oof_preds_mlp = np.zeros((X.shape[0], num_classes))
    test_preds_lgb = np.zeros((X_test.shape[0], num_classes))
    test_preds_mlp = np.zeros((X_test.shape[0], num_classes))

    # Record per-fold F1 scores
    lgb_fold_f1, mlp_fold_f1, blended_fold_f1 = [], [], []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
        print(f"\n===== Fold {fold}/{n_splits} =====")

        X_tr_lgb, X_val_lgb = X_lgb[tr_idx], X_lgb[val_idx]
        X_tr_mlp, X_val_mlp = X_scaled_for_mlp[tr_idx], X_scaled_for_mlp[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        # ----- LightGBM -----
        lgb_train = lgb.Dataset(X_tr_lgb, label=y_tr)
        lgb_val = lgb.Dataset(X_val_lgb, label=y_val, reference=lgb_train)
        params = {
            'objective': 'multiclass',
            'num_class': num_classes,
            'metric': 'multi_logloss',
            'learning_rate': 0.03,
            'num_leaves': 31,
            'max_depth': -1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 0.1,
            'min_data_in_leaf': 20,
            'verbosity': -1,
            'seed': 123,
            'n_jobs': -1,
        }

        clf = lgb.train(
            params,
            lgb_train,
            valid_sets=[lgb_train, lgb_val],
            num_boost_round=2000,
            callbacks=[early_stopping(100), log_evaluation(100)]
        )

        oof_preds_lgb[val_idx] = clf.predict(X_val_lgb, num_iteration=clf.best_iteration)
        test_preds_lgb += clf.predict(X_test_lgb, num_iteration=clf.best_iteration) / n_splits

        y_val_pred_lgb = np.argmax(oof_preds_lgb[val_idx], axis=1)
        f1_lgb = f1_score(y_val, y_val_pred_lgb, average='macro')
        lgb_fold_f1.append(f1_lgb)
        print(f"LightGBM Fold {fold} F1: {f1_lgb:.4f}")

        # ----- MLP -----
        mlp_model = train_mlp_fold(X_tr_mlp, y_tr, X_val_mlp, y_val,
                                   num_classes=num_classes, device=device,
                                   epochs=120, batch_size=64, lr=15e-4, patience=15)

        proba_val_mlp = predict_mlp_proba(mlp_model, X_val_mlp, device=device)
        oof_preds_mlp[val_idx] = proba_val_mlp
        proba_test_mlp = predict_mlp_proba(mlp_model, X_test_scaled_for_mlp, device=device)
        test_preds_mlp += proba_test_mlp / n_splits

        y_val_pred_mlp = np.argmax(oof_preds_mlp[val_idx], axis=1)
        f1_mlp = f1_score(y_val, y_val_pred_mlp, average='macro')
        mlp_fold_f1.append(f1_mlp)
        print(f"MLP Fold {fold} F1: {f1_mlp:.4f}")

        # ----- Weighted Blending -----
        y_val_pred_blend = np.argmax(oof_preds_lgb[val_idx] * 0.72 + oof_preds_mlp[val_idx] * 0.28, axis=1)
        f1_blend = f1_score(y_val, y_val_pred_blend, average='macro')
        blended_fold_f1.append(f1_blend)
        print(f"Blended (LGB+MLP) Fold {fold} F1: {f1_blend:.4f}")

    ########################
    # Overall OOF results
    ########################
    print("\n===== Overall OOF results =====")
    y_pred_lgb = np.argmax(oof_preds_lgb, axis=1)
    oof_f1_lgb = f1_score(y, y_pred_lgb, average='macro')
    print(f"LightGBM OOF F1: {oof_f1_lgb:.5f} | Each Fold: {[round(x,4) for x in lgb_fold_f1]}")

    y_pred_mlp = np.argmax(oof_preds_mlp, axis=1)
    oof_f1_mlp = f1_score(y, y_pred_mlp, average='macro')
    print(f"MLP OOF F1: {oof_f1_mlp:.5f} | Each Fold: {[round(x,4) for x in mlp_fold_f1]}")

    blended_oof = 0.72 * oof_preds_lgb + 0.28 * oof_preds_mlp
    y_pred_blended = np.argmax(blended_oof, axis=1)
    oof_f1_blended = f1_score(y, y_pred_blended, average='macro')
    print(f"Blended (LGB+MLP) OOF F1: {oof_f1_blended:.5f} | Each Fold: {[round(x,4) for x in blended_fold_f1]}")

    ########################
    # Save final submissions
    ########################
    print("\n===== Generating Final Submissions =====")

    # LightGBM only
    final_pred_lgb = np.argmax(test_preds_lgb, axis=1)
    submission_lgb = pd.DataFrame({
        'id': test_df['id'] if 'id' in test_df.columns else np.arange(len(test_df)),
        'label': final_pred_lgb
    })
    submission_lgb.to_csv('lightgbm_submission.csv', index=False)
    print("Saved: lightgbm_submission.csv")
    print("LightGBM Test Prediction Distribution:\n", pd.Series(final_pred_lgb).value_counts())

    # Weighted blended (0.72 LGB + 0.28 MLP)
    BLEND_W = 0.72
    print(f"\n===== Generating Blended ({BLEND_W:.2f} LGB + {1 - BLEND_W:.2f} MLP) submission =====")
    final_blended_test = BLEND_W * test_preds_lgb + (1 - BLEND_W) * test_preds_mlp
    final_pred_blend = np.argmax(final_blended_test, axis=1)

    submission_blend = pd.DataFrame({
        'id': test_df['id'] if 'id' in test_df.columns else np.arange(len(test_df)),
        'label': final_pred_blend
    })
    submission_blend.to_csv(f'blended_w{BLEND_W:.2f}_submission.csv', index=False)
    print(f"Saved: blended_w{BLEND_W:.2f}_submission.csv")
    print("Blended Test Prediction Distribution:\n", pd.Series(final_pred_blend).value_counts())


if __name__ == '__main__':
    main(train_path='train.csv', test_path='test.csv', n_splits=5)

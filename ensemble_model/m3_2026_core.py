"""Shared probability, blending, and evaluation functions."""
from __future__ import annotations
import hashlib
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

SEASONS = (2024, 2025)
EDGES = np.array([5, 10, 15, 20, 25, 30, 45], dtype=float)
CHECKPOINTS = (600, 300, 120)
M0_FEATURES = ('margin', 'seconds_fraction', 'margin_urgency')
STATE_KEY = ['season', 'game_id', 'checkpoint']
STATE_BOUNDARY = ['cursor', 'actual_seconds', 'home_score', 'away_score']
def sha256(path):
    hash_ = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(1024 * 1024), b''):
            hash_.update(data)
    return hash_.hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def write_csv(path, frame):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(tmp, index=False, float_format='%.17g')
    os.replace(tmp, path)


def read_states(path, fields):
    return pd.read_csv(path, usecols=fields, dtype={key: str for key in
                       ('game_id', 'cursor', 'home_team', 'away_team')})


def join_matched_states(left, right, fields):
    """Require equality of keys and supplied state identity fields."""
    on = STATE_KEY + list(fields)
    if left[on].isna().any().any() or right[on].isna().any().any():
        raise ValueError('Missing matched state fields')
    if left.duplicated(STATE_KEY).any() or right.duplicated(STATE_KEY).any():
        raise ValueError('Duplicate matched state keys')
    joined = left.merge(right, on=on, validate='one_to_one', sort=False)
    if len(joined) != len(left) or len(joined) != len(right):
        raise ValueError('Forecasts do not match the complete state cohort')
    return joined


def m0_features(df):
    margin = pd.to_numeric(df.home_score).to_numpy(float) - pd.to_numeric(df.away_score).to_numpy(float)
    remaining = pd.to_numeric(df.actual_seconds).to_numpy(float)
    if not (np.isfinite(remaining).all() and np.all((remaining >= 0) & (remaining <= 1200))):
        raise ValueError('M0: invalid second-half seconds')
    return np.column_stack((margin, remaining/1200.0, margin/np.sqrt(1.0 + remaining/60.0)))


def fit_m0(states):
    if states.home_win.nunique() != 2:
        raise ValueError('M0: both outcome classes required')
    estimator = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    estimator.fit(m0_features(states), states.home_win.astype(int))
    scaler, logistic = estimator.steps[0][1], estimator.steps[1][1]
    return {'features': list(M0_FEATURES), 'scale_mean': scaler.mean_.tolist(),
            'scale_std': scaler.scale_.tolist(), 'coefficients': logistic.coef_[0].tolist(),
            'intercept': float(logistic.intercept_[0]), 'games': int(states.game_key.nunique()),
            'states': len(states), 'seasons': [2024, 2025],
            'C': 1.0, 'max_iter': 2000}


def predict_m0(states, fitted):
    x = (m0_features(states)-np.asarray(fitted['scale_mean'])) / np.asarray(fitted['scale_std'])
    return expit(x@np.asarray(fitted['coefficients'])+float(fitted['intercept']))


def evaluate_equal_game(df,prob):
    p=np.clip(np.asarray(df[prob],dtype=float),1e-12,1-1e-12)
    y=np.asarray(df.home_win,dtype=float)
    out=pd.DataFrame({'game_id':df.game_id.to_numpy(),'brier':(p-y)**2,
                       'log_loss':-(y*np.log(p)+(1-y)*np.log1p(-p))})
    scores=out.groupby('game_id')[['brier','log_loss']].mean().mean()
    return {'brier':float(scores.brier),'log_loss':float(scores.log_loss),
            'games':int(df.game_id.nunique()),'states':len(df)}


# M3 probability blending and whole-game evaluation
FEATURE_NAMES = ('p_m0', 'p_m2b', 'margin_div_20', 'log_clock_normalized', 'model_disagreement')
EPS = 1e-12


def features(df, macro, micro):
    a = df[macro].to_numpy(float)
    b = df[micro].to_numpy(float)
    margin = df.home_score.to_numpy(float) - df.away_score.to_numpy(float)
    seconds = df.actual_seconds.to_numpy(float)
    return np.column_stack([a, b, margin / 20.0,
                            np.log1p(seconds) / np.log1p(1200.0), a - b])


def game_row_weights(df):
    _, ids = np.unique(df.game_id.to_numpy(), return_inverse=True)
    counts = np.bincount(ids)
    return 1.0 / (len(counts) * counts[ids])


def log_loss(p, y):
    q = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(q) + (1-y) * np.log1p(-q))


def constant_fit(df, macro, micro):
    a = df[macro].to_numpy(float)
    b = df[micro].to_numpy(float)
    y = df.home_win.to_numpy(float)
    wt = game_row_weights(df)

    def loss(w):
        return float(np.dot(wt, log_loss(w*a+(1-w)*b, y)))

    opt = minimize_scalar(loss, bounds=(0, 1), method='bounded',
                          options={'xatol': 1e-10})
    if not opt.success:
        raise RuntimeError(f'Constant weight solver failed: {opt.message}')
    return float(min([(0.0, loss(0.0)), (1.0, loss(1.0)),
                      (float(opt.x), loss(float(opt.x)))], key=lambda e: e[1])[0])


def clock_feature(df):
    return np.log1p(df.actual_seconds.to_numpy(float)) / np.log1p(1200.) - .5


def fit_clock_gate(df, macro, micro, constant_weight):
    clock = clock_feature(df)
    b = df[micro].to_numpy(float)
    difference = df[macro].to_numpy(float) - b
    y = df.home_win.to_numpy(float)
    row_weights = game_row_weights(df)
    penalty = .001

    def objective(params):
        intercept, slope = params
        weight = expit(intercept + slope * clock)
        probability = b + weight * difference
        safe = np.clip(probability, EPS, 1 - EPS)
        active = (probability > EPS) & (probability < 1 - EPS)
        gradient = row_weights * active * (safe - y) / (safe * (1 - safe))
        gradient *= difference * weight * (1 - weight)
        loss = np.dot(row_weights, log_loss(probability, y)) + penalty * slope**2
        return loss, np.array([gradient.sum(), np.dot(gradient, clock) + 2 * penalty * slope])

    start = [logit(np.clip(constant_weight, 1e-5, 1 - 1e-5)), 0.]
    opt = minimize(objective, start, method='L-BFGS-B', jac=True,
                   bounds=[(-12., 12.), (None, None)], options={'ftol': 1e-14, 'gtol': 1e-10})
    if not opt.success or not np.isfinite(opt.x).all():
        raise RuntimeError(f'Clock gate solver failed: {opt.message}')
    return {'intercept': float(opt.x[0]), 'slope': float(opt.x[1]),
            'ridge_slope_penalty': penalty,
            'clock_transform': 'log1p(actual_seconds)/log1p(1200)-0.5'}


def predict_clock_gate(df, fit, macro, micro):
    weight = expit(fit['intercept'] + fit['slope'] * clock_feature(df))
    return weight * df[macro] + (1 - weight) * df[micro]


def unpack(theta, width, dimensions):
    n = dimensions * width
    w = theta[:n].reshape((dimensions, width))
    b = theta[n:n+width]
    v = theta[n+width:n+2*width]
    intercept = theta[-1]
    return w, b, v, intercept


def predict_gate(x, theta, width):
    w, b, v, intercept = unpack(theta, width, x.shape[1])
    h = np.tanh(x@w+b)
    return expit(h@v+intercept)


def loss_and_gradient(theta, x, a, b, y, row_weights, penalty, width):
    """Exact gradient of equal-game log-loss + ridge penalty on network weights."""
    dimensions = x.shape[1]
    w, hidden_bias, v, intercept = unpack(theta, width, dimensions)
    hidden = np.tanh(x@w+hidden_bias)
    gate = expit(hidden@v+intercept)
    pred = gate*a+(1-gate)*b
    safe = np.clip(pred, EPS, 1-EPS)
    likelihood = float(np.dot(row_weights, log_loss(pred, y)))
    regularizer = 0.5*penalty*(np.sum(w*w)+np.sum(hidden_bias**2)+np.sum(v*v))
    # Chain rule: dL/dp * dp/dgate * dgate/dz.
    active = (pred > EPS) & (pred < 1-EPS)
    dldz = np.where(active, (safe-y)/(safe*(1-safe)) * (a-b) * gate*(1-gate), 0.0)
    dldz *= row_weights
    grad_v = hidden.T@dldz + penalty*v
    grad_i = dldz.sum()
    hidden_grad = dldz[:, None] * v[None, :] * (1-hidden**2)
    grad_w = x.T@hidden_grad + penalty*w
    grad_b = hidden_grad.sum(axis=0)+penalty*hidden_bias
    gradient = np.r_[grad_w.ravel(), grad_b, grad_v, grad_i]
    return likelihood+regularizer, gradient


def train_network(df, macro, micro, width, penalty, seeds, maxiter):
    raw = features(df, macro, micro)
    center = raw.mean(axis=0)
    scale = raw.std(axis=0)
    scale[scale < 1e-9] = 1.0
    x = (raw-center)/scale
    a = df[macro].to_numpy(float)
    b = df[micro].to_numpy(float)
    y = df.home_win.to_numpy(float)
    rw = game_row_weights(df)
    c = constant_fit(df, macro, micro)
    models = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        # Weak randomized hidden network initially; gate starts near constant M3-A.
        w0 = rng.normal(0, 0.08, (x.shape[1], width))
        b0 = np.zeros(width)
        v0 = rng.normal(0, 0.015, width)
        i0 = float(logit(np.clip(c, 1e-5, 1 - 1e-5)))
        t0 = np.r_[w0.ravel(), b0, v0, i0]
        opt = minimize(loss_and_gradient, t0,
                       args=(x, a, b, y, rw, penalty, width),
                       method='L-BFGS-B', jac=True,
                       bounds=[(-6.,6.)]*(len(t0)-1)+[(-12.,12.)],
                       options={'maxiter': maxiter, 'ftol': 1e-12, 'gtol': 1e-8})
        if not np.isfinite(opt.fun) or not np.isfinite(opt.x).all():
            raise ValueError(f'Seed {seed}: optimizer produced nonfinite result')
        if not opt.success and np.linalg.norm(opt.jac) > 1e-5:
            raise RuntimeError(f'Seed {seed}: optimizer failed: {opt.message}')
        gate = predict_gate(x, opt.x, width)
        train_loss = float(np.dot(rw, log_loss(gate*a+(1-gate)*b, y)))
        models.append({'seed': seed, 'weights': opt.x.tolist(),
                       'train_log_loss': train_loss, 'penalized_objective': float(opt.fun),
                       'iterations': int(opt.nit), 'converged': bool(opt.success)})
    return {'width': width, 'l2_penalty': penalty, 'feature_names': list(FEATURE_NAMES),
            'center': center.tolist(), 'scale': scale.tolist(), 'models': models,
            'constant_macro_weight': c,
            'train_games': int(df.game_id.nunique()), 'train_states': len(df)}


def predict_ensemble(df, fit, macro, micro):
    raw = features(df, macro, micro)
    x = (raw-np.asarray(fit['center']))/np.asarray(fit['scale'])
    a = df[macro].to_numpy(float)
    b = df[micro].to_numpy(float)
    prob_list = []
    gate_list = []
    for model in fit['models']:
        gate = predict_gate(x, np.asarray(model['weights']), fit['width'])
        gate_list.append(gate)
        prob_list.append(gate*a+(1-gate)*b)
    probs = np.stack(prob_list)
    gates = np.stack(gate_list)
    return probs.mean(axis=0), gates.mean(axis=0), probs, gates


def model_metrics(df, predictions):
    y = df.home_win.to_numpy(float)
    out = {'game_id': df.game_id.to_numpy()}
    for name, p in predictions.items():
        out[name+'_brier'] = (p-y)**2
        out[name+'_logloss'] = log_loss(p, y)
    mean_per_game = pd.DataFrame(out).groupby('game_id', sort=False).mean(numeric_only=True)
    return {name: {'brier': float(mean_per_game[name+'_brier'].mean()),
                   'log_loss': float(mean_per_game[name+'_logloss'].mean())}
            for name in predictions}


def paired_bootstrap(df, p_a, p_b, repetitions, seed):
    y = df.home_win.to_numpy(float)
    by_game = pd.DataFrame({'game_id': df.game_id.to_numpy(),
                            'brier': (p_a-y)**2-(p_b-y)**2,
                            'log_loss': log_loss(p_a,y)-log_loss(p_b,y)}).groupby('game_id', sort=False).mean()
    rng = np.random.default_rng(seed)
    result = {}
    for metric in ('brier','log_loss'):
        differences = by_game[metric].to_numpy()
        boot = np.empty(repetitions)
        for start in range(0,repetitions,64):
            n = min(64,repetitions-start)
            picks = rng.integers(0, len(differences), size=(n,len(differences)))
            boot[start:start+n] = differences[picks].mean(axis=1)
        result[metric] = {'delta':float(differences.mean()),
                          'ci95':np.quantile(boot,[0.025,0.975]).tolist()}
    return result

"""Train, evaluate (on VALIDATION only) and log Model A."""
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src import baselines, data, models, tracking

BASE_CFG = dict(model='model_A', lr=1e-3, batch_size=32, optimizer='adam', filters=16,
                dropout=0.3, activation='relu', augment=True, use_class_weights=True,
                epochs=25, patience=5, seed=42, reduce_lr=False, input_shape=(64, 64, 1))


def make_cfg(**overrides):
    """Model A configuration = BASE_CFG with the given overrides."""
    return {**BASE_CFG, **overrides}


def run_model_a(cfg, ctx, tag):
    """Train one Model A configuration and log it.

    ctx needs: X_train, y_train, X_val, y_val, class_weights, exp_dir, out_dir,
    author, data_tag. The test set is never touched here.
    """
    out_dir = Path(ctx['out_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f'model_{tag}.keras'

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(cfg['seed'])
    model = models.build_model_A(dropout=cfg['dropout'], activation=cfg['activation'],
                                 input_shape=cfg['input_shape'], filters=cfg['filters'])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=cfg['lr']),
                  loss='binary_crossentropy',
                  metrics=[tf.keras.metrics.BinaryAccuracy(name='accuracy'),
                           tf.keras.metrics.Recall(name='recall'),
                           tf.keras.metrics.AUC(name='auc')])

    train_ds = data.make_dataset(ctx['X_train'], ctx['y_train'], training=True,
                                 augment=cfg['augment'], batch_size=cfg['batch_size'])
    val_ds = data.make_dataset(ctx['X_val'], ctx['y_val'], batch_size=cfg['batch_size'])

    callbacks = [tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=cfg['patience'],
                                                  restore_best_weights=True),
                 tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor='val_loss',
                                                    save_best_only=True)]
    if cfg['reduce_lr']:
        callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=3, min_lr=1e-5))

    start = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=cfg['epochs'],
                     class_weight=ctx['class_weights'] if cfg['use_class_weights'] else None,
                     callbacks=callbacks, verbose=2)
    train_time = time.time() - start
    h = {k: [float(x) for x in v] for k, v in hist.history.items()}
    best = int(np.argmin(h['val_loss']))

    model = tf.keras.models.load_model(ckpt)          # best-val-loss weights, for sure
    prob = model.predict(val_ds, verbose=0).ravel()
    m = baselines.evaluate_binary(ctx['y_val'], prob)

    # Training metrics without augmentation/dropout, for a fair train vs validation comparison
    train_prob = model.predict(data.make_dataset(ctx['X_train'], ctx['y_train'],
                                                 batch_size=cfg['batch_size']), verbose=0).ravel()
    train_m = baselines.evaluate_binary(ctx['y_train'], train_prob)

    h_id = tracking.config_hash({**cfg, '_data': ctx['data_tag'], '_who': 'baseline_engineer'})
    fields = {k: cfg[k] for k in ['model', 'lr', 'batch_size', 'optimizer', 'filters', 'dropout',
                                  'activation', 'augment', 'use_class_weights', 'epochs',
                                  'patience', 'seed']}
    fields.update(
        author=ctx['author'], study=(f"model_A|{tag}|data={ctx['data_tag']}|reduce_lr={cfg['reduce_lr']}"
                                f"|input={cfg['input_shape'][0]}x{cfg['input_shape'][1]}"),
        epochs_run=len(h['loss']), best_epoch=best + 1, train_time_s=round(train_time, 1),
        params=int(model.count_params()), train_loss=h['loss'][best], train_acc=h['accuracy'][best],
        val_loss=h['val_loss'][best], val_acc=m['acc'],
        val_recall_PNEUMONIA=m['recall_PNEUMONIA'], val_recall_NORMAL=m['recall_NORMAL'],
        val_precision_PNEUMONIA=m['precision_PNEUMONIA'], val_f1_PNEUMONIA=m['f1_PNEUMONIA'],
        val_macro_f1=m['macro_f1'], val_auc=m['auc'])
    run_id, added = tracking.log_run(fields, ctx['exp_dir'], h_id)
    curves = Path(ctx['exp_dir']) / 'curves'
    curves.mkdir(parents=True, exist_ok=True)
    if added:   # never overwrite the curves of a run that is already in the log
        (curves / f'{run_id}.json').write_text(json.dumps(h))
    print(f"[{'logged' if added else 'already in log'}] {run_id} ({tag}) "
          f"val_recall={m['recall_PNEUMONIA']:.3f} val_auc={m['auc']:.3f} best_epoch={best + 1}")
    return {'tag': tag, 'run_id': run_id, 'cfg': cfg, 'history': h, 'prob': prob, 'metrics': m, 'train_metrics': train_m,
            'val_loss': h['val_loss'][best], 'best_epoch': best + 1, 'train_time_s': train_time,
            'params': int(model.count_params()), 'ckpt': str(ckpt)}


def plot_learning_curves(runs, path=None):
    """Train (dashed) vs validation (solid) loss / accuracy / recall for several runs."""
    fig, axes = plt.subplots(len(runs), 3, figsize=(15, 3.6 * len(runs)), squeeze=False)
    for r, run in zip(axes, runs):
        h = run['history']
        for ax, key, title in zip(r, ['loss', 'accuracy', 'recall'],
                                  ['Loss (BCE)', 'Accuracy', 'Recall (PNEUMONIA)']):
            ax.plot(h[key], '--', label='train')
            ax.plot(h['val_' + key], '-', label='validation')
            ax.axvline(run['best_epoch'] - 1, color='gray', ls=':', label='best epoch')
            ax.set_title(f"{run['tag']}: {title}")
            ax.set_xlabel('Epoch')
        r[0].legend()
    plt.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    plt.show()

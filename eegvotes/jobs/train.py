"""Train networks for a list of settings, seeds and folds, one run at a time on every GPU.

    --settings small image,epochs=4,loss=dirichlet --seeds 0 1 2 --folds 0 1 2 3 4

A setting is a preset of `eegvotes.training` and its changes. Reads the output of eeg-votes-windows.
Group 5 is dropped before anything is computed. All settings and folds of the first seed come
first, so a job that runs out of time still leaves complete seeds.

The private output has a folder for every run with run.json (settings, seed, fold, commit, time,
losses), predictions.npz (row in windows.csv and six logits of every held-out window) and model.pt.
A run that failed leaves failed.txt in its folder and the others go on.
"""

import argparse
import json
import multiprocessing
import os
import queue
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eegvotes.networks import network_input
from eegvotes.training import FOLDS, read_settings, run


def signals_file(root=Path("/kaggle/input")):
    return next(root.rglob("signals.npy"))


def load(path, device, low, high, every=1, batch=256):
    """Table and filtered signals of groups 0 to 4. `row` keeps the place in windows.csv."""
    windows = pd.read_csv(path.parent / "windows.csv")
    windows["row"] = np.arange(len(windows))
    table = windows[windows.patient_group < FOLDS].iloc[::every].reset_index(drop=True)
    stored, parts = np.load(path, mmap_mode="r"), []
    for rows in np.array_split(table.row.to_numpy(), max(1, len(table) // batch)):
        part = torch.from_numpy(np.array(stored[rows])).to(device)
        parts.append(network_input(part, low, high).half())
    return table, torch.cat(parts)


def folder_of(out, text, seed, fold):
    return out / f"{text.replace(',', '_')}_seed{seed}_fold{fold}"


def work(device, tasks, path, out, options, start):
    """Take runs from the queue until it is empty or the next one would end too late."""
    loaded, longest = None, {}
    while True:
        try:
            text, seed, fold = tasks.get(timeout=5)
        except queue.Empty:
            return
        spent = time.time() - start
        if options.hours and spent + longest.get(text, 0) > 3600 * options.hours:
            print(f"no time for {text} seed {seed} fold {fold}", flush=True)
            continue
        folder = folder_of(out, text, seed, fold)
        folder.mkdir(parents=True, exist_ok=True)
        begin = time.time()
        try:
            settings = read_settings(text)
            band = (settings.low, settings.high)
            if loaded is None or loaded[0] != band:
                loaded = None  # frees the memory of the last one
                loaded = band, *load(path, torch.device(device), *band, options.every)
                print(f"{device}: signals after {time.time() - begin:.0f} s", flush=True)
            table, signals = loaded[1:]
            trained = time.time()
            model, rows, logits, record = run(table, signals, settings, fold, seed)
        except Exception:
            (folder / "failed.txt").write_text(traceback.format_exc(), encoding="utf-8")
            print(f"FAILED {folder.name}\n{traceback.format_exc()}", flush=True)
            continue
        minutes = (time.time() - trained) / 60
        longest[text] = max(longest.get(text, 0), time.time() - begin)
        record.update(
            name=text,
            seed=seed,
            fold=fold,
            minutes=round(minutes, 2),
            commit=os.environ.get("EEGVOTES_COMMIT", ""),
            settings=asdict(settings),
        )
        np.savez(folder / "predictions.npz", row=table.row.to_numpy()[rows], logits=logits)
        half = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
        torch.save(half, folder / "model.pt")
        del model, half
        (folder / "run.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        losses = record["loss"] + record.get("second_loss", [])
        print(
            f"{folder.name}: {minutes:.1f} min, {record['windows']} windows, loss "
            + " ".join(f"{x:.3f}" for x in losses),
            flush=True,
        )


def main(arguments=None, path=None, out=Path()):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--settings", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(FOLDS)))
    parser.add_argument("--hours", type=float, default=0, help="start no run that would end later")
    parser.add_argument("--every", type=int, default=1, help="tiny version: every n-th window")
    options = parser.parse_args(arguments)
    for text in options.settings:
        read_settings(text)  # a typing error ends the job here and not after an hour
    path = path or signals_file()
    context = multiprocessing.get_context("spawn")
    tasks, start = context.Queue(), time.time()
    names = []
    for seed in options.seeds:
        for text in options.settings:
            for fold in options.folds:
                tasks.put((text, seed, fold))
                names.append(folder_of(out, text, seed, fold))
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    print(len(names), "runs on", devices, flush=True)
    if len(devices) == 1:
        work(devices[0], tasks, path, out, options, start)
    else:
        workers = [
            context.Process(target=work, args=(d, tasks, path, out, options, start))
            for d in devices
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
    done = sum((name / "run.json").exists() for name in names)
    print(f"{done} of {len(names)} runs complete after {(time.time() - start) / 3600:.2f} h")
    if not done:
        raise SystemExit("no run was completed")


if __name__ == "__main__":
    main()

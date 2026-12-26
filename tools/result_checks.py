"""Открытые проверки основных результатов. Выполняются только внутри ядра работы.

Описание каждой проверки также включается в студенческое задание.
"""
from __future__ import annotations

import hashlib
import json
import math
import runpy
from pathlib import Path


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close(actual, expected, field, tol=1e-6):
    require(not isinstance(actual, (bool, str)) and math.isfinite(actual)
            and math.isclose(actual, expected, abs_tol=tol, rel_tol=1e-7),
            f"{field}: получено {actual!r}, ожидалось {expected!r} (допуск {tol})")


def unique(rows, key, expected, label):
    result = {key(row): row for row in rows}
    require(len(result) == len(rows) and set(result) == set(expected),
            f"{label}: проверьте набор строк и отсутствие повторов")
    return result


def control_scores(frame, c=1.0, standardize=False):
    """Независимый пересчёт метрик из исходных строк на фиксированном разбиении."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    train, test = train_test_split(frame, test_size=.25, random_state=42, stratify=frame["target"])
    model = LogisticRegression(C=c, max_iter=200, random_state=42)
    if standardize:
        model = make_pipeline(StandardScaler(), model)
    model.fit(train.drop(columns="target"), train["target"])
    scores = model.predict_proba(test.drop(columns="target"))[:, 1]
    y = test["target"]
    return {"accuracy": accuracy_score(y, scores >= .5), "f1": f1_score(y, scores >= .5),
            "roc_auc": roc_auc_score(y, scores)}


def repeatability(files, ns):
    """В `dataset_manifest.json` нужны `file, rows, columns`. В `reproducibility.json` — `two_identical_runs` и `metrics`.
    Проверяются CSV, его SHA-256, настройки обучения и совпадение обеих метрик с повторным запуском."""
    import pandas as pd
    config = files["config.yaml"]
    manifest = files["dataset_manifest.json"]
    record = files["run_record.json"]
    result = files["reproducibility.json"]
    path = ns["DATA_ROOT"] / "lab01_train.csv"
    data = pd.read_csv(path)
    require(manifest["rows"] == len(data) == config["dataset"]["n_samples"] == 2000
            and manifest["columns"] == list(data) == [f"f{i}" for i in range(12)] + ["target"]
            and manifest["file"] == record["data_file"] == path.name, "dataset_manifest.json: сверьте с CSV")
    require(record["data_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest(),
            "run_record.json: data_sha256 не совпадает с CSV")
    require(config == record["config"] and record["fast_dev_run"] is False
            and record["seed"] == config["train"]["seed"] == 42 and config["train"]["test_size"] == .25
            and config["model"]["C"] == 1 and config["model"]["max_iter"] == 200
            and all(record[k] for k in ("split", "code", "env")), "run_record.json: проверьте конфигурацию")
    require(result["two_identical_runs"] is True, "reproducibility.json: запуски не совпали")
    replay = control_scores(data, standardize=True)
    for k in ("roc_auc", "f1"):
        require(0 < replay[k] <= 1, f"{k}: проверьте обучение на выданной выборке")
        for entry in (record["metrics"], result["metrics"], ns["run_a"], ns["run_b"]):
            close(entry[k], replay[k], f"повтор обучения, {k}")


def images(files, ns):
    """В `image_report.json` укажите `builder_image_mb, runtime_image_mb, saved_mb`, в `digest_policy.json` —
    `checks` с флагами `pinned_is_immutable, latest_is_immutable`. CI сверяет размеры, Compose и обработку ссылок."""
    sizes = files["image_report.json"]
    for stage in ("builder", "runtime"):
        expected = 130 + sum(item[2] for item in ns["DOCKERFILE_STAGES"][stage])
        close(sizes[stage + "_image_mb"], expected, f"image_report.json, {stage}")
    close(sizes["saved_mb"], sizes["builder_image_mb"] - sizes["runtime_image_mb"], "saved_mb")
    api = files["docker-compose.lab.yml"]["services"]["model-api"]
    limits = api["deploy"]["resources"]["limits"]
    ports = api["ports"]
    require(api["build"]["target"] == "runtime" and any(
        (str(port.get("published")) == str(port.get("target")) == "8000") if isinstance(port, dict)
        else str(port).split("/")[0].split(":")[-2:] == ["8000", "8000"] for port in ports)
        and "/health" in str(api["healthcheck"]["test"]) and "MODEL_PATH" in str(api["environment"])
        and float(limits["cpus"]) == 1 and str(limits["memory"]).lower() in {"512m", "512mb", "536870912"},
        "docker-compose.lab.yml: проверьте target, порты, healthcheck, MODEL_PATH и лимиты")
    flags = files["digest_policy.json"]["checks"]
    require(flags["pinned_is_immutable"] is True and flags["latest_is_immutable"] is False,
            "digest_policy.json: тег и digest имеют разные гарантии")
    for ref, pinned in (("r:latest", False), ("r@sha256:abc", False), ("r@sha256:" + "ab"*32, True)):
        require(ns["parse_ref"](ref)["pinned"] is pinned, f"parse_ref: {ref}")


def snapshots(files, ns):
    """CI проверяет оба CSV, объекты по MD5 и восстановленную версию. В `versioning_summary.json`
    укажите `versions, distinct_md5, complete, reproducible_restore`. Три последних поля — логические."""
    import pandas as pd
    meta, runs = files["dvc_meta.json"], files["lineage.json"]
    summary = files["versioning_summary.json"]
    require(set(meta) == set(runs) == set(summary["versions"]) == {"v1.0", "v1.1"},
            "Проверьте теги в метаданных, lineage и сводке")
    frames = []
    for tag in ("v1.0", "v1.1"):
        src = ns["DATA_ROOT"] / f"lab03_dataset_{tag}.csv"
        raw = src.read_bytes()
        digest = hashlib.md5(raw).hexdigest()
        entry = meta[tag]
        require(entry["path"] == src.name and entry["version"] == tag and entry["size"] == len(raw)
                and entry["md5"] == runs[tag]["data_md5"] == digest
                and (Path("artifacts/objects") / digest).read_bytes() == raw,
                f"{tag}: проверьте dvc_meta.json, lineage.json и объект в кеше")
        frames.append(pd.read_csv(src))
        require(runs[tag]["seed"] == 42 and runs[tag]["test_size"] == .25, "lineage.json: разбиение")
        close(runs[tag]["metrics"]["accuracy"], control_scores(frames[-1])["accuracy"], f"{tag}, accuracy")
    a, b = frames
    require(len(a) == len(b) == 3000 and a[["target", "x2"]].equals(b[["target", "x2"]])
            and ((b.x1 - a.x1 - 1).abs() < 1e-8).all(), "Ожидается сдвиг только x1")
    restored = Path(ns["restored_path"])
    original = ns["DATA_ROOT"] / "lab03_dataset_v1.0.csv"
    require(not restored.samefile(original) and restored.read_bytes() == original.read_bytes()
            and all(summary[k] is True for k in ("distinct_md5", "complete", "reproducible_restore")),
            "versioning_summary.json: проверьте восстановление v1.0 в отдельный файл")


def tracking(files, ns):
    """В `best_run.json` нужны `run_id, params, metrics`. Пишите `C, seed, data_md5, test_size` в params,
    `f1` в metrics. У трёх повторов задайте `params.repeat=true`. CI проверяет журнал и выбор лучшего запуска."""
    import pandas as pd
    best = files["best_run.json"]
    dataset = pd.read_csv(ns["DATA_FILE"])
    root = Path("artifacts/mlruns") / ns["EXPERIMENT"] / "runs"
    digest = hashlib.md5(Path(ns["DATA_FILE"]).read_bytes()).hexdigest()
    series = []
    for directory in root.iterdir():
        if not directory.is_dir():
            continue
        params = {p.stem: json.loads(p.read_text()) for p in (directory / "params").glob("*.json")}
        f1 = json.loads((directory / "metrics/f1.json").read_text())
        require(0 <= f1 <= 1 and params["data_md5"] == digest and params["seed"] == 42
                and params["test_size"] == .25, f"Проверьте запуск {directory.name} и версию CSV")
        if not params.get("repeat"):
            close(f1, control_scores(dataset, params["C"])["f1"], f'F1 при C={params["C"]}')
            series.append((directory.name, params, f1))
    require(len([d for d in root.iterdir() if d.is_dir()]) == 7, "Нужны четыре запуска и три повтора")
    require(sorted(r[1]["C"] for r in series) == [.01, .1, 1, 10], "Проверьте основную сетку C")
    rid, params, f1 = min(series, key=lambda r: (-r[2], r[1]["C"]))
    require(best["run_id"] == rid and best["params"] == params, "best_run.json: максимум F1, затем минимум C")
    close(best["metrics"]["f1"], f1, "best_run.json, f1")
    config = json.loads((root / rid / "artifacts/config.json").read_text())
    require(config["C"] == params["C"] and config["data_md5"] == digest, "config.json: запуск не воспроизводится")


def registry(files, ns):
    """Поля `gate.json` — `candidate_f1, baseline_f1, min_delta, decision`. В `registry.json` сохраните
    список записей, в `rollback.json` — массив номеров версий. CI сверяет порог, алиасы и последовательность отката."""
    gate = files["gate.json"]
    close(gate["candidate_f1"], ns["f1_candidate"], "gate.json, candidate_f1")
    close(gate["candidate_f1"], control_scores(ns["df_clean"][["x1", "x2", "target"]])["f1"], "F1 кандидата")
    expected = "approved" if gate["candidate_f1"] > .935 else "rejected"
    require(0 <= gate["candidate_f1"] <= 1 and gate["baseline_f1"] == .93 and gate["min_delta"] == .005
            and gate["decision"] == expected, "gate.json: проверьте строгий порог")
    for f1, decision in ((.935, "rejected"), (.935001, "approved")):
        require(ns["quality_gate"](f1) == decision, f"quality_gate на границе {f1}")
    rows = files["registry.json"]
    demo = [r for r in rows if r["name"] == "demo"]
    actual = [r for r in rows if r["name"] == "lab05-classifier"]
    require(len(actual) == int(expected == "approved")
            and (not actual or "candidate" in actual[0]["aliases"]), "registry.json: не соблюдён допуск модели")
    if actual:
        close(actual[0]["f1"], gate["candidate_f1"], "registry.json, f1")
    require(sorted(r["version"] for r in demo) == [1, 2]
            and [r["version"] for r in demo if "champion" in r["aliases"]] == [1]
            and files["rollback.json"] == [1, 2, 1], "Проверьте историю отката и владельца champion")


def service(files, ns):
    """CI загружает `build_app` из `service.py` и проверяет маршруты до и после прогрева.
    В `api_contract.json` храните логические результаты, в `bottleneck_report.json` — `rows, single_s, batch_s, speedup`.
    Для сверки квантилей сохраните в ядре `latencies` в секундах."""
    import numpy as np
    from fastapi.testclient import TestClient
    factory = runpy.run_path("artifacts/service.py")["build_app"]
    app = factory(lambda x: int(sum(x) > 0), "ci-probe")
    with TestClient(app) as client:
        def predict(features):
            return client.post("/predict", json={"features": features})
        require(client.get("/health").status_code == 200 and client.get("/ready").status_code == 503
                and predict([1, 0]).status_code == 503, "service.py: проверьте холодный старт")
        app.state.ready = True
        require(client.get("/ready").status_code == 200 and client.get("/version").json()["model_version"] == "ci-probe",
                "service.py: готовность или версия")
        for features in ([1], [1, 2, 3], [True, 1], ["1", 0]):
            require(predict(features).status_code == 422, f"service.py: ожидался 422 для {features}")
        for features, label in (([1, 0], 1), ([-1.0, .5], 0)):
            res = predict(features)
            require(res.status_code == 200 and res.json() == {"prediction": label, "model_version": "ci-probe"},
                    "service.py: неверный ответ /predict")
    require({"/predict", "/version", "/ready", "/health"} <= set(files["openapi.json"]["paths"])
            and all(v is True for v in files["api_contract.json"].values()), "Проверьте OpenAPI и api_contract.json")
    load, batch = files["load_report.json"], files["bottleneck_report.json"]
    require(load["requests"] == batch["rows"] == len(ns["latencies"]) == 1000
            and load["error_rate"] == 0 and load["rps"] > 0, "load_report.json: размер серии, ошибки или RPS")
    for q in (50, 95, 99):
        close(load[f"p{q}_ms"], np.percentile(ns["latencies"], q) * 1000, f"p{q}_ms", .00051)
    require(batch["single_s"] > 0 and batch["batch_s"] > 0, "Длительности должны быть положительными")
    close(batch["speedup"], batch["single_s"] / batch["batch_s"], "speedup", .001)


def testing(files, ns):
    """В `pytest_report.json` и `negative_control.json` укажите `exit_code, passed, failed, errors`.
    Последние два поля — списки имён тестов. В `api_source` укажите `lab06` или `fixture`.
    Для `publish` используйте правило `if: $CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH`.
    CI проверяет оба прогона и зависимости публикации."""
    report, control = files["pytest_report.json"], files["negative_control.json"]
    require(report["exit_code"] == 0 and report["passed"] >= 17 and report["errors"] == report["failed"] == []
            and report["api_source"] in {"lab06", "fixture"}, "pytest_report.json: проверьте расширенный набор")
    require(control["exit_code"] == 1 and control["errors"] == []
            and control["failed"] == ["test_model_beats_baseline"],
            "negative_control.json: ожидается ровно один отказ теста качества")
    ci = files["ci_config.yml"]
    stages = ["lint", "test", "quality-gate", "build", "publish"]
    require(ci["stages"] == stages, "ci_config.yml: порядок стадий")
    publish = ci["publish"]
    needs = {job if isinstance(job, str) else job["job"] for job in publish["needs"]}
    require({ci[job]["stage"] for job in needs} >= set(stages[:-1])
            and publish["stage"] == "publish", "ci_config.yml: проверьте needs у publish")
    rules = [r for r in publish["rules"] if r.get("when") != "never"]
    require(rules and all(r.get("if", "").replace(" ", "") == "$CI_COMMIT_BRANCH==$CI_DEFAULT_BRANCH"
                          for r in rules), "ci_config.yml: ограничьте publish основной веткой")


def monitoring(files, ns):
    """CI сверяет `drift_report.json` с двумя окнами, блоки `rule, decisions` в `retrain_decision.json` (в `decisions` запишите все четыре варианта действия по сценариям)
    и поля `window_reference, window_drifted, drift_features, retrain_trigger` в `dashboard_snapshot.json`.
    Для сдвига средних берите выборочное стандартное отклонение первого окна (`ddof=1`). В каждом окне нужны `n, counters.predictions_total, latency_count, latency_p95_ms`."""
    ref, cur = ns["ref_window"], ns["drifted_window"]
    report, dash = files["drift_report.json"], files["dashboard_snapshot.json"]
    require(len(ref) == len(cur) == len(ns["ref_preds"]) == len(ns["cur_preds"]) == 2000,
            "Оба окна должны содержать по 2000 наблюдений")
    stats = {c: abs(cur[c].mean() - ref[c].mean()) / ref[c].std() for c in ("x1", "x2")}
    # Две категории. Полное вариационное расстояние равно разности долей класса 1 по модулю.
    stats["prediction"] = abs(ns["ref_preds"].mean() - ns["cur_preds"].mean())
    for name, value in stats.items():
        feature = report["features"][name]
        close(feature["feature_stat"], value, f"drift_report.json, {name}", .000051)
        close(dash["drift_features"][name], value, f"dashboard_snapshot.json, {name}", .000051)
        require(feature["tau"] == .25 and feature["drifted"] is bool(value > .25), f"Порог сдвига {name}")
    require(report["any_drift"] is True, "drift_report.json: ожидается сдвиг на выданном трафике")
    for name in ("window_reference", "window_drifted"):
        window = dash[name]
        require(window["n"] == window["latency_count"] == window["counters"]["predictions_total"] == 2000
                and window["latency_p95_ms"] >= 0, f"dashboard_snapshot.json: {name}")
    rule = files["retrain_decision.json"]["rule"]
    decisions = files["retrain_decision.json"]["decisions"]
    require(rule["min_interval_days"] == 7 and rule["data_drift_detected"] is True
            and {"watch", "no_action", "investigate", "retrain"} <= set(decisions.values()),
            "retrain_decision.json: сверьте правило и четыре сценария")
    decision = ns["retrain_decision"]
    require(dash["retrain_trigger"] == decision(rule, None) == "watch"
            and decision(rule, True, 6) == "investigate" and decision(rule, True, 7) == "retrain",
            "Проверьте решение без меток и на границе интервала")


def scheduler(files, ns):
    """Колонки `sacct_summary.csv` — `job, state, req_mem_mb, demand_mem_mb, req_time_min, demand_time_min,
    mem_headroom_pct`. В `gpu_run_analysis.json` сохраните в `analysis` поля `queue_s, startup_s,
    gpu_mem_utilization`. CI сверяет лимиты, причины завершения и единицы измерения."""
    job = files["sbatch_spec.json"]
    require(job["mem_mb"] == 2048 and job["time_min"] == 30 and job["cpus_per_task"] == 4
            and job["partition"] == "cpu" and job["gpus"] == 0 and "%j" in job["output"], "sbatch_spec.json: ресурсы")
    require(ns["finish"]({"job": job}, 2048, 30) == "COMPLETED"
            and ns["finish"]({"job": job}, 2049, 31) == "TIMEOUT", "finish: граница и приоритет причин")
    cases = ns["cases"]
    rows = unique(files["sacct_summary.csv"], lambda r: r["job"], [c["job_name"] for c in cases], "sacct_summary.csv")
    require(len(rows) == 3, "Нужны все три задания")
    for case in cases:
        key, peak, duration = case["job_name"], case["peak"], case["runtime"]
        row = rows[key]
        require(row["req_mem_mb"] == 2048 and row["demand_mem_mb"] == peak
                and row["req_time_min"] == 30 and row["demand_time_min"] == duration, f"{key}: ресурсы")
        expected = "TIMEOUT" if duration > 30 else "OUT_OF_MEMORY" if peak > 2048 else "COMPLETED"
        require(files["job_outcomes.json"][key] == row["state"] == expected, f"{key}: проверьте итоговый статус")
        close(row["mem_headroom_pct"], 100 * (1 - peak / 2048), f"{key}: запас памяти, %", .051)
    analysis = files["gpu_run_analysis.json"]["analysis"]
    require(analysis["queue_s"] == 14 * 60 and analysis["startup_s"] == 95, "GPU: длительности в секундах")
    close(analysis["gpu_mem_utilization"], 61234 / 81559, "GPU: доля памяти", .00051)


def memory(files, ns):
    """В `laptop_verdicts.csv` пишите `bits` как `int4, int8, fp16`. В `quantization_benchmark.csv` нужны
    `bits` (число), `weights_gb, ttft_s, decode_s, total_s, tokens_per_s`. В `prompt_sensitivity.csv` —
    `prompt_tokens, gen_tokens, ttft_s, total_s`. CI сверяет веса, KV-кеш, бюджет и время декода."""
    profiles = ns["configs"]
    names = {p["name"] for p in profiles}
    require(len(names) == 3, "Нужны все три профиля")
    rows = unique(files["memory_table.csv"], lambda r: r["model"], names, "memory_table.csv")
    bits = {"int4": 4, "int8": 8, "fp16": 16}
    verdicts = unique(files["laptop_verdicts.csv"], lambda r: (r["model"], r["bits"]),
                      {(name, b) for name in names for b in bits}, "laptop_verdicts.csv")
    for p in profiles:
        name = p["name"]
        kv = 4 * p["layers"] * p["kv_heads"] * p["head_dim"] * 2048 / 1e9
        close(rows[name]["kv_2k_fp16_gb"], kv, f"{name}, KV")
        for label, width in bits.items():
            weights = p["params_m"] * width / 8000
            close(rows[name][f"weights_{label}_gb"], weights, f"{name}, {label}")
            verdict = verdicts[name, label]
            total = weights + kv + 1
            close(verdict["total_gb"], total, f"{name}, total_gb")
            require(verdict["fits"] is (total <= 16), f"{name}, бюджет 16 ГБ")
    model = rows[profiles[1]["name"]]
    kv_token = model["kv_2k_fp16_gb"] / 2048
    benchmarks = unique(files["quantization_benchmark.csv"], lambda r: r["bits"], bits.values(), "разрядности")
    for label, width in bits.items():
        row, weights = benchmarks[width], model[f"weights_{label}_gb"]
        close(row["weights_gb"], weights, f"{label}, веса", .0051)
        close(row["ttft_s"], (weights + 256 * kv_token) / 30, f"{label}, TTFT")
        close(row["decode_s"], 99 * (weights + (256 + 50) * kv_token) / 30, f"{label}, декод")
        close(row["total_s"], row["ttft_s"] + row["decode_s"], f"{label}, total_s")
        close(row["tokens_per_s"], 99 / row["decode_s"], f"{label}, токенов/с", .001)
    trials = unique(files["prompt_sensitivity.csv"], lambda r: (r["prompt_tokens"], r["gen_tokens"]),
                    {(p, n) for p in (64, 256, 1024) for n in (16, 64)}, "длины промпта и ответа")
    for (prompt, length), row in trials.items():
        close(row["ttft_s"], (model["weights_int4_gb"] + prompt * kv_token) / 30, "TTFT")
        require(row["total_s"] > row["ttft_s"], "Проверьте полное время ответа")


def throughput(files, ns):
    """В `serving_summary.csv` используйте `backend, concurrency, ttft_mean_s, tpot_mean_s, ttft_p95_s,
    tpot_p95_s, window_s, throughput_tok_s, good_share, goodput_rps`. В `operating_point.json` укажите
    `slo` с `ttft_s, tpot_s, min_share` и `chosen` с `backend, concurrency, goodput_rps`.
    В `backend_comparison.json` используйте `tpot_ratio_vllm_over_sglang` и `throughput_ratio_sglang_over_vllm`
    со значениями по уровням. В `interpretation.json` нужны `peak_tokens` и `selected` с полями
    `backend, concurrency` каждого режима. CI пересчитывает метрики по сырым запросам."""
    import pandas as pd
    trace = pd.read_csv(ns["DATA_ROOT"] / "lab11_benchmark_raw.csv")
    keys = {(b, c) for b in ("vllm", "sglang") for c in (1, 4, 8, 16)}
    rows = unique(files["serving_summary.csv"], lambda r: (r["backend"], r["concurrency"]), keys, "serving_summary.csv")
    require(len(trace) == 160 and trace.groupby("request_id")[["prompt_tokens", "gen_tokens"]].nunique().eq(1).all().all(),
            "Для каждого request_id длины должны совпадать при всех режимах")
    candidates = []
    for (backend, level), row in rows.items():
        g = trace[(trace.backend == backend) & (trace.concurrency == level)]
        require(len(g) == 20 and set(g.request_id) == set(range(20)), f"{backend}/{level}: запросы")
        interval = g.end_s.max() - g.start_s.min()
        tpot = (g.end_s - g.start_s - g.ttft_s) / (g.gen_tokens - 1)
        good = (g.ttft_s <= .3) & ((g.gen_tokens == 1) | (tpot <= .05))
        rate = good.sum() / interval
        expected = dict(window_s=interval, throughput_tok_s=g.gen_tokens.sum() / interval,
                        ttft_mean_s=g.ttft_s.mean(), tpot_mean_s=tpot.mean(), ttft_p95_s=g.ttft_s.quantile(.95),
                        tpot_p95_s=tpot.quantile(.95), good_share=good.mean(), goodput_rps=rate)
        for k, v in expected.items():
            close(row[k], v, f"serving_summary.csv, {backend}/{level}, {k}")
        if good.mean() >= .95:
            candidates.append((-rate, level, backend))
    require(candidates, "На исходной нагрузке нужна хотя бы одна допустимая конфигурация")
    minus_rate, level, backend = min(candidates)
    comparison = files["backend_comparison.json"]
    for concurrency in (1, 4, 8, 16):
        v, s = rows["vllm", concurrency], rows["sglang", concurrency]
        close(comparison["tpot_ratio_vllm_over_sglang"][str(concurrency)],
              v["tpot_mean_s"] / s["tpot_mean_s"], "отношение TPOT", .00051)
        close(comparison["throughput_ratio_sglang_over_vllm"][str(concurrency)],
              s["throughput_tok_s"] / v["throughput_tok_s"], "отношение скорости генерации", .00051)
    slo = files["operating_point.json"]["slo"]
    require((slo["ttft_s"], slo["tpot_s"], slo["min_share"]) == (.3, .05, .95), "slo: пороги в секундах")
    obs = files["interpretation.json"]
    fastest = max(rows, key=lambda key: rows[key]["throughput_tok_s"])
    require((obs["peak_tokens"]["backend"], obs["peak_tokens"]["concurrency"]) == fastest
            and (obs["selected"]["backend"], obs["selected"]["concurrency"]) == (backend, level),
            "interpretation.json: сверьте максимум токенов/с и выбор по SLO")
    point = files["operating_point.json"]["chosen"]
    require((point["backend"], point["concurrency"]) == (backend, level), "operating_point.json: выбор при SLO")
    close(point["goodput_rps"], -minus_rate, "operating_point.json, goodput_rps")
    require(ns["find_operating_point"](ns["bench_df"].copy(), 0, 0) is None, "Пересчитайте метрики при нулевых порогах")


def capacity(files, ns):
    """Укажите `model` во всех таблицах и в каждом элементе списков `deployment_options.json` и
    `deployment_recommendations.json`. В рекомендации нужны `gpus, scheme, multi_node, replicas_for_ha, hour_cost_usd`.
    В `multinode_analysis.json` CI сверяет `analysis.estimated_read_s` и `analysis.fraction_of_startup`."""
    models = ns["models"]
    names = {m["name"] for m in models}
    require(len(names) == 2, "Ожидаются два профиля")

    def table(name):
        return unique(files[name], lambda r: r["model"], names, name)

    memory_plan, gpu_plan = table("memory_plan.csv"), table("gpu_plan.csv")
    options, plans = table("deployment_options.json"), table("deployment_recommendations.json")
    for m in models:
        key = m["name"]
        row, gpu, plan, option = memory_plan[key], gpu_plan[key], plans[key], options[key]
        weights = m["params_b"] * m["bits"] / 8
        kv = 4 * m["layers"] * m["kv_heads"] * m["head_dim"] * 32768 * 5 / 1e9
        activations = 2e-5 * 32768 * 5
        total = weights + kv + activations
        for field, value in (("weights_gb", weights), ("kv_gb", kv), ("activations_gb", activations), ("total_gb", total)):
            close(row[field], value, f"{key}, {field}")
        minimum = math.ceil(total / 72)
        count = next((k for k in (1, 2, 4, 8) if k >= minimum), None)
        require(count is not None, f"{key}: проверьте параметры учебного профиля")
        require(gpu["min_gpus"] == minimum and gpu["gpus"] == option["gpus"] == plan["gpus"] == count,
                f"{key}: проверьте доступную память и округление TP")
        require(plan["replicas_for_ha"] == 2 and plan["multi_node"] is False
                and plan["scheme"] == gpu["scheme"], f"{key}: схема и резерв")
        close(option["hour_cost_usd"], count * 12, f"{key}: цена реплики")
        close(plan["hour_cost_usd"], 2 * count * 12, f"{key}: цена с резервом")
    analysis = files["multinode_analysis.json"]["analysis"]
    read = 328.5 * 2**30 / 3.2e9
    close(analysis["estimated_read_s"], read, "Чтение весов в секундах", .0051)
    close(analysis["fraction_of_startup"], read / (22 * 60), "Доля чтения", .00051)


CHECKS = {1: repeatability, 2: images, 3: snapshots, 4: tracking, 5: registry, 6: service,
          7: testing, 8: monitoring, 9: scheduler, 10: memory, 11: throughput, 12: capacity}


def validate(number, names, namespace):
    import pandas as pd
    import yaml
    files = {}
    for name in names:
        path = Path("artifacts") / name
        try:
            if path.suffix == ".json":
                files[name] = json.loads(path.read_text(encoding="utf-8"))
            elif path.suffix in {".yaml", ".yml"}:
                files[name] = yaml.safe_load(path.read_text(encoding="utf-8"))
            elif path.suffix == ".csv":
                files[name] = pd.read_csv(path).to_dict("records")
            else:
                continue
            require(isinstance(files[name], (list, dict)) and files[name], "ожидается непустая таблица или объект")
        except Exception as exc:
            raise ValueError(f"{name}: {exc}") from exc
    try:
        CHECKS[number](files, namespace)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError(f"Работа {number:02}: проверьте поля и типы отчёта, а также переменные из задания ({exc})") from exc

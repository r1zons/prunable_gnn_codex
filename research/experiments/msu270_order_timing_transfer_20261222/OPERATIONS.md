# Исполнение на МГУ‑270 и сбор

Пилоты 374186 и 374187 успешно завершены. Slurm принял 374211–374222 последовательной цепочкой через `afterany`. Графы, checkpoint и ранги см. в [INPUTS.json](INPUTS.json). Исполняемый коммит `fd08af12c53b5a1c629a764068b29e7a6a559c6d`, SHA‑256 файла `source.sha256` — `2ac6ea79add35d1bdcbd4d79b88ba437046d0ba05e2527862f14bf194fa30759`. Лимиты и размещение зафиксированы в [EXECUTION.json](EXECUTION.json). Рабочая среда Python 3.12.3, PyTorch 2.5.1+cu118, PyG 2.4.0. Codex на GPT‑6 использован для реализации, тестов, подготовки Slurm, независимой проверки и оформления отчёта.

```bash
PYTHONPATH=src:scripts python -m pytest -ra tests/test_msu270_order_transfer.py tests/test_msu270_followup.py tests/test_msu270_replication_boundary.py
shasum -c research/experiments/msu270_order_timing_transfer_20261222/DESIGN.sha256
sacct -nX -P -j 374211,374212,374213,374214,374215,374216,374217,374218,374219,374220,374221,374222 \
  -o JobIDRaw,JobName,State,ExitCode,Elapsed,Timelimit,NodeList
```

Сбор после терминальных статусов выполняется `bash collect_msu270_order_transfer.sh "$CAMPAIGN" "$INVENTORY" all` на стороне МГУ‑270 с потоком stdout в локальный архив. При необходимости параметр `arxiv` или `products` ограничивает поток одним графом. После распаковки требуется `shasum -c files.sha256`. Сверить для каждого задания `INTENT`, `sbatch.out` и `ACCEPTED` с `scheduler.psv`. В `RUNS.json` нужны job ID строкой, state, exit_code, source_sha256. Сырые попытки, checkpoints и журналы хранятся вне Git, общий граф и OGB-данные остаются на МГУ‑270.

```bash
export PYTHONPATH=src:scripts
python scripts/verify_msu270_order_transfer.py "$COLLECTED" "$VERIFIED"
python scripts/plot_msu270_order_transfer.py "$VERIFIED" "$FIGURES"
```

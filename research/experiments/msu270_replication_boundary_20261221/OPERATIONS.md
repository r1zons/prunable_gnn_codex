# Воспроизведение и проверка

Рабочая ветка `research/msu270-replication-boundary-20261221`. Исполняемый payload зафиксирован в `a6c5b521b63019da5e3961a91fc39e01526850b2`, хеш `source.sha256` — `7637a962493aa00661b68541651339352767176c3dcbba7fe819507fde0f437a`. Пилотная локальная проверка использовала pytest из окружения Python 3.8 и локальный Python 3.14.3 для регрессии архивов. Версии кластерного окружения фиксируются внутри `identity.json`. Codex на GPT-6 использовался при реализации обвязки, подготовке и проверке запуска, написании скриптов сверки и документации.

## Заморозка и подготовка

```bash
python3 scripts/freeze_msu270_replication_boundary.py "${GNN_ARTIFACT_ROOT}/msu270-replication-boundary-20261221/payload"
shasum -c research/experiments/msu270_replication_boundary_20261221/DESIGN.sha256
PYTHONPATH=src:scripts python -m pytest -rA tests/test_msu270_replication_boundary.py
```

Берётся только Git-снимок в утверждённом коммите. Репозиторий, исходные задания и экспериментальные данные соседних кампаний сохраняются. На сервере требуется смонтированный каталог с ранее проверенными Products inputs и Python, а также новый каталог кампании. При недоступности оригинального адреса Arxiv берётся исторический транспорт. Его SHA-256 и восемь распакованных членов сверяются до первого обучения.

## Slurm

```bash
cd "$CAMPAIGN/payload"
sha256sum --quiet -c source.sha256
bash scripts/submit_msu270_replication_boundary.sh products pilot "$PRODUCTS_INPUTS" "$CAMPAIGN" "$NODE" 00:25:00 -
bash scripts/submit_msu270_replication_boundary.sh arxiv pilot "$PRODUCTS_INPUTS" "$CAMPAIGN" "$NODE" 00:25:00 "$PRODUCTS_PILOT_ID"
sacct -nX -P -j "$JOB_IDS" -o JobIDRaw,JobName,State,ExitCode,Elapsed,Timelimit,NodeList,AllocTRES
```

Пилотам соответствуют `products-pilot` и `arxiv-pilot` в `submission`. Числовые ключи `17011`, `17021`, `17033` зарезервированы под основной запуск. Перед production обязательны успешный Slurm exit, `completed.json` для того же датасета и замороженная ресурсная оценка. Последовательность задаётся через предыдущий job ID. Повторный запуск скрипта с той же парой датасет/seed блокируется каталогом квитанций. При сетевом сбросе сначала читаются `INTENT`, `sbatch.out` и `ACCEPTED` и сверяется расписание.

## Сбор

Внешний архив включает исходные `rows`, `dense/best.pt` и траекторию обучения, планы, решения, парные замеры, fingerprint каждой матрицы, логи и квитанции. Резидентный кэш данных и файлы графов остаются на МГУ‑270. В манифесте сбора указываются `job` строкой, `seed` числом, `dataset`, `folder`, `state` и `source_sha256`.

```bash
PYTHONPATH=src:scripts python scripts/verify_msu270_replication_boundary.py "$COLLECTED" "$ANALYSIS" "$RUN_MANIFEST"
python scripts/plot_msu270_replication_boundary.py "$ANALYSIS"
```

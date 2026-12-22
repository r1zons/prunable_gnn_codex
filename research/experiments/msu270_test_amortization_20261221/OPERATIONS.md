# Исполнение и продолжение сбора

Основной код Slurm зафиксирован в `144c3785cb240936e2f6a52a524fc691d638e2aa`. SHA-256 `source.sha256` — `32df92ab680b90d1e2ac0a9cb92d52468a5de5258356605792841267906c2f80`. Пилоты 372807 и 372808 успешно завершились. Локальные проверки — 28 PASS. Три повтора для каждого режима кэша и checkpoint. [Настройки ресурсов](EXECUTION.json) · [Принятые задания и последний наблюдавшийся статус](SUBMISSION.json).

Локальное наблюдение остановлено по просьбе пользователя. Slurm продолжает обработку цепочки. Test и измерения стоимости ещё не собраны и не проверены локально. При продолжении сначала сверить исходные квитанции `INTENT`, `sbatch.out` и `ACCEPTED` и состояние существующих заданий.

```bash
sacct -nX -P -j 372823,372824,372825,372826,372827,372828,372829,372830,372831,372832 \
  -o JobIDRaw,JobName,State,ExitCode,Elapsed,Timelimit,NodeList
```

В архив сбора входят `inputs-{arxiv,products}/{ready,job}.json`, каталоги `cost-*-job-*` и `test-{arxiv,products}`, квитанции подачи, `slurm.*` и зафиксированный исходный манифест. Из состава исключены staging-тензоры, файлы матриц и OGB-данные. На сервере сформировать SHA-256 для каждого файла, локально сверить после распаковки. Для `RUNS.json` записать job ID как строку, `state`, `exit_code` и хеш исполнения `source_sha256`.

Сначала независимо проверить Experiment 4. Затем проверить gated test и выполнить пересечение точных идентичностей.

```bash
export PYTHONPATH=src:scripts
python scripts/verify_msu270_followup_cost.py "$COLLECTED" "$COST"
python scripts/verify_msu270_followup_test.py "$COLLECTED" "$TEST"
python scripts/summarize_msu270_followup.py "$TEST" "$COST" "$SUMMARY"
python scripts/plot_msu270_followup.py "$TEST" "$COST" "$FIGURES"
```

Codex на GPT-6 использовался при реализации протоколов, тестов, подготовке Slurm и написании программ последующей сверки. Локальная среда Python 3.8.20, пилоты Python 3.12.3, PyTorch 2.5.1+cu118 и PyG 2.4.0.

## Состояние после сбора

Девять основных Slurm-заданий завершились с кодом `0:0`. У 372832 код `1:0`. В отчёт входят полный эксперимент стоимости и все 51 test-строка Arxiv. Для воспроизведения сверки по этому архиву передайте `--allow-incomplete` в `verify_msu270_followup_test.py`. В этом режиме программа проверяет полноту манифеста, все доступные test-квитанции и отдельно записывает пропуски. [Итоговый отчёт](REPORT.md) · [Терминальный манифест](results/RUNS.json).

"""Seed-TTS-eval (zh) scaffold for the "First take / Final / Flagged %" numbers of the Drama 3 report (§5.1, Table 4).

  requests.py  request builder: a zh set -> requests.jsonl in the run-dir format (batch_generate.py --requests)
  flags.py     signal checks on one take: waveform and finish_reason only; never ASR, CER or SIM
  takes.py     regeneration subset (regen-requests) and the Final view (assemble)
  report.py    the First take / Final / Flagged % table from scores/cer.jsonl and scores/sim.jsonl
  cli.py       python -m d3eval.seedtts <command> (see the module docstring there)
"""

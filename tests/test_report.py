from ftlab import report

MACHINE = {"chip": "Apple M1 Max", "model": "MacBookPro18,4", "total_ram_gb": 32.0, "gpu_limit_gb": 24.96,
           "macos": "27.2", "versions": {"torch": "2.15.0"}}


def _row(spec, status, **kw):
    return {"spec": spec, "method": "lora", "model": "Qwen/Qwen2.5-0.5B-Instruct", "target_model": "",
            "seq_len": 2048, "status": status, **kw}


def test_table_has_one_line_per_row_including_failures():
    rows = [
        _row("lora_05b@2048", "ok", trainable_params=8_798_208, peak_driver_gb=6.5, peak_rss_gb=1.2,
             median_step_s=1.8, tokens_per_s=1137.8, final_loss=2.31),
        _row("full_ft_15b@2048", "OOM", reason="MPS backend out of memory"),
        _row("qlora_7b_gc@2048", "swapped", reason="swap grew 1.4 GB by step 3"),
    ]
    table = report.render_table(rows)
    lines = table.splitlines()
    assert len(lines) == 2 + len(rows)
    assert "8.8M" in lines[2] and "6.50" in lines[2] and "1138" in lines[2]
    assert "| OOM |" in lines[3] and "| swapped |" in lines[4]


def test_summary_lists_machine_and_failure_reasons(tmp_path):
    rows = [_row("full_ft_15b@2048", "OOM", reason="MPS backend out of memory")]
    out = report.write_outputs(rows, tmp_path, MACHINE, {"2048": {"kept": 7573, "scanned": 18949, "kept_pct": 40.0}})
    text = (tmp_path / "summary.md").read_text()
    assert "Apple M1 Max" in text and "24.96" not in text and "25.0 GB" in text
    assert "MPS backend out of memory" in text and "7573 of 18949" in text
    assert (tmp_path / "results.jsonl").read_text().count("\n") == 1
    assert out["summary"].endswith("summary.md")


def test_report_cli_rerenders(tmp_path, capsys):
    report.write_outputs([_row("lora_05b@2048", "ok")], tmp_path, MACHINE)
    (tmp_path / "summary.md").unlink()
    report.main(["--dir", str(tmp_path)])
    assert (tmp_path / "summary.md").exists()
    assert "lora_05b@2048" in capsys.readouterr().out


def test_readme_table_is_replaced_between_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"# x\n\n{report.README_START}\nold\n{report.README_END}\n\nafter\n")
    report.update_readme([_row("lora_05b@2048", "ok")], readme)
    text = readme.read_text()
    assert "old" not in text and "lora_05b@2048" in text and text.endswith("after\n")

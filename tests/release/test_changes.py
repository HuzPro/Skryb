from release.changes import changes


def test_new_fixed_and_faster_things_are_listed_and_upkeep_is_not() -> None:
    text = changes([
        "release: v0.31.0",
        "fix: a silent microphone says so",
        "test: wait for the window",
        "feat(ui)!: words appear while you talk",
        "docs: shorter README",
        "perf: the model stays on the graphics card",
        "fix: Qwen's names list is used on Arabic too.",
        "",
        "feat:",
    ])

    assert text == (
        "### New\n- Words appear while you talk.\n\n"
        "### Fixed\n- A silent microphone says so.\n- Qwen's names list is used on Arabic too.\n\n"
        "### Faster and lighter\n- The model stays on the graphics card."
    )


def test_a_release_with_only_upkeep_lists_nothing() -> None:
    assert changes(["release: v0.31.1", "chore: tidy", "refactor: one helper"]) == ""

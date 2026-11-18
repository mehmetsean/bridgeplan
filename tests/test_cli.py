import pytest

import bridgeplan
from bridgeplan import cli

COMMANDS = [
    ["fetch"],
    ["build", "data/raw"],
    ["evaluate", "data/raw"],
    ["plan", "data/panel.npz"],
    ["reproduce"],
    ["reproduce", "--quick"],
]


def test_version() -> None:
    assert bridgeplan.__version__


@pytest.mark.parametrize("argv", COMMANDS)
def test_stub_exits_2_with_message(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(argv) == 2
    out = capsys.readouterr()
    assert out.out == ""
    assert "not built yet" in out.err
    assert argv[0] in out.err


def test_no_command_is_an_error() -> None:
    with pytest.raises(SystemExit) as e:
        cli.main([])
    assert e.value.code == 2


def test_defaults() -> None:
    args = cli.build_parser().parse_args(["plan", "p.npz"])
    assert args.budget_level == 1.0
    assert args.plan_sample == 0.05

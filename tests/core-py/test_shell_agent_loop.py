"""Shell AgentLoop — canonical-loop adapter behaviour at the REPL seam.

The shell loop used to carry its own decode/approval/iteration copy; it now
drives ``domain.agents``' canonical ``AgentLoop`` behind the same REPL
contract (sync ``generate_fn``, y/n/quit prompt, ``answer`` final). These
tests pin that contract: safe tools never prompt, dangerous tools prompt
and honour deny/quit, exhaustion reports the old max-iterations string,
and plain model text is a final answer — never executed as a command.
"""

import json

from domain.shell._internal.agent_loop import AgentLoop


def fence(name, args):
    return "```tool_call\n" + json.dumps({"name": name, "args": args}) + "\n```"


class FakeIO:
    def __init__(self, answers=()):
        self.answers = list(answers)
        self.writes = []

    def write(self, text, end="\n"):
        self.writes.append(text)

    def read(self, prompt=""):
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


class FakeRepl:
    def __init__(self, io):
        self.io = io
        self.lines = []
        self.commands = []

    def _print(self, text=""):
        self.lines.append(text)

    def execute(self, command):
        self.commands.append(command)
        return (f"ran: {command}", 0)

    @property
    def text(self):
        return "\n".join(self.lines)


class ScriptedGenerate:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if not self.replies:
            raise AssertionError("generate_fn called past scripted replies")
        return self.replies.pop(0)


def make_loop(repl, generate, **kwargs):
    return AgentLoop(repl, generate, **kwargs)


class TestShellAgentLoop:
    def test_read_file_auto_approved_then_answer(self, tmp_path):
        note = tmp_path / "note.txt"
        note.write_text("hello from disk")
        repl = FakeRepl(FakeIO())
        generate = ScriptedGenerate(
            [
                fence("read_file", {"path": str(note)}),
                fence("answer", {"message": "task finished"}),
            ]
        )
        result = make_loop(repl, generate).run("read the note")

        assert result == "task finished"
        assert "hello from disk" in repl.text
        assert repl.io.writes == []  # safe tool: never prompted
        assert "```tool_call" in generate.prompts[0]
        assert "read_file" in generate.prompts[0]

    def test_run_command_approved_executes(self):
        repl = FakeRepl(FakeIO(["y"]))
        generate = ScriptedGenerate(
            [
                fence("run_command", {"command": "ls"}),
                fence("answer", {"message": "done"}),
            ]
        )
        result = make_loop(repl, generate).run("list files")

        assert result == "done"
        assert repl.commands == ["ls"]
        assert "ran: ls" in repl.text

    def test_run_command_denied_skips_execution(self):
        repl = FakeRepl(FakeIO(["n"]))
        generate = ScriptedGenerate(
            [
                fence("run_command", {"command": "rm -rf build"}),
                fence("answer", {"message": "understood"}),
            ]
        )
        result = make_loop(repl, generate).run("clean up")

        assert result == "understood"
        assert repl.commands == []
        assert "Skipped" in repl.text

    def test_quit_aborts_run(self):
        repl = FakeRepl(FakeIO(["quit"]))
        generate = ScriptedGenerate([fence("run_command", {"command": "ls"})])
        result = make_loop(repl, generate).run("list files")

        assert result == ""
        assert repl.commands == []
        assert "aborted" in repl.text

    def test_max_iterations_reported(self, tmp_path):
        note = tmp_path / "note.txt"
        note.write_text("x")
        repl = FakeRepl(FakeIO())
        prompts = []

        def generate(prompt):
            prompts.append(prompt)
            return fence("read_file", {"path": str(note)})

        result = make_loop(repl, generate, max_iterations=2).run("loop forever")

        assert result == "Max iterations reached."
        assert len(prompts) == 2

    def test_plain_text_is_final_never_executed(self):
        repl = FakeRepl(FakeIO())
        generate = ScriptedGenerate(["just do the thing"])
        result = make_loop(repl, generate).run("do it")

        assert result == "just do the thing"
        assert repl.commands == []

    def test_generate_failure_returns_empty(self):
        repl = FakeRepl(FakeIO())

        def generate(prompt):
            raise RuntimeError("model down")

        result = make_loop(repl, generate).run("anything")

        assert result == ""
        assert "Failed to get plan" in repl.text

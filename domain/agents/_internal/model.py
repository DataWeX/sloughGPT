"""Model domains — thin namespace accessors over ToolRegistry.

Three verb namespaces backed by the same ToolRegistry:
- model.infer.*      → search, read, recall, analyze_image, analyze_data, generate_image, qa, memory, index, context
- model.compute.*    → test, benchmark, lint, status, run, dispatch, list, cancel, schedule, routines, run_routine, scaffold, write, control, checkpoints, profile_memory, analyze_dependencies, find_callers, detect_circular_imports
- model.operate.*    → health, logs, services, diagnose, processes, network, gpu, memory_snapshot, deploy, rollback, scale, heal_rule, heal_rules, heal, monitor, audit, drift, deployments

Job classes = capability subsets per agent type.
"""

from __future__ import annotations

from domain.agents._internal.tools import ToolRegistry, get_tool_registry

# Job class capability subsets (the ONLY variation across agent types)
JOB_CLASSES = {
    "general": {
        "infer": [
            "model.search", "model.read", "model.recall", "model.analyze_image",
            "model.analyze_data", "model.generate_image", "model.qa", "model.memory",
        ],
        "compute": [
            "compute.run", "compute.scaffold", "compute.write",
        ],
        "operate": [
            "operate.health", "operate.logs",
        ],
    },
    "coder": {
        "infer": [
            "model.search", "model.read", "model.recall", "model.analyze_image",
            "model.analyze_data", "model.qa", "model.memory", "model.index", "model.context",
        ],
        "compute": [
            "compute.run", "compute.test", "compute.lint",
            "compute.control", "compute.checkpoints", "compute.scaffold", "compute.write",
            "compute.analyze_dependencies", "compute.find_callers", "compute.detect_circular_imports",
            "compute.profile_memory",
        ],
        "operate": [
            "operate.diagnose", "operate.deploy", "operate.health", "operate.logs",
        ],
    },
    "operator": {
        "infer": [
            "model.search", "model.recall", "model.index", "model.context", "model.memory",
        ],
        "compute": [
            "compute.run", "compute.test", "compute.lint",
            "compute.benchmark", "compute.dispatch", "compute.schedule",
            "compute.status", "compute.list", "compute.cancel",
            "compute.routines", "compute.run_routine", "compute.control",
            "compute.checkpoints", "compute.profile_memory",
            "compute.analyze_dependencies", "compute.find_callers", "compute.detect_circular_imports",
        ],
        "operate": [
            "operate.health", "operate.services", "operate.logs", "operate.diagnose",
            "operate.processes", "operate.network", "operate.gpu", "operate.memory_snapshot",
            "operate.deploy", "operate.rollback", "operate.scale", "operate.monitor",
            "operate.audit", "operate.drift", "operate.deployments", "operate.heal",
            "operate.heal_rule", "operate.heal_rules",
        ],
    },
}

# Singleton ModelDomains per job class (created once, reused everywhere)
_model_domains: dict[str, "ModelDomains"] = {}


def get_model_domains(job_class: str = "general") -> "ModelDomains":
    """Get or create ModelDomains singleton for a job class."""
    if job_class not in _model_domains:
        _model_domains[job_class] = ModelDomains(job_class)
    return _model_domains[job_class]


class ModelDomains:
    """Three thin domain wrappers over ToolRegistry — stateless, delegate to tools.execute()."""

    def __init__(self, job_class: str):
        self.job_class = job_class
        registry = get_tool_registry()
        tool_names = self._flatten_caps(job_class)
        self._tools = registry.subset(tool_names)
        self.infer = InferDomain(self._tools)
        self.compute = ComputeDomain(self._tools)
        self.operate = OperateDomain(self._tools)

    def _flatten_caps(self, job_class: str) -> list[str]:
        caps = JOB_CLASSES.get(job_class, JOB_CLASSES["general"])
        tools = []
        for domain, verbs in caps.items():
            tools.extend(verbs)
        return tools


# ── Infer Domain (model.infer.*) ─────────────────────────────────────────────

class InferDomain:
    """Model-facing inference tools: search, read, recall, analyze, generate, qa, memory, index, context."""

    def __init__(self, tools: ToolRegistry):
        self._tools = tools

    async def search(self, query: str, num_results: int = 3) -> dict:
        return await self._tools.execute("model.search", {"query": query, "num_results": num_results})

    async def read(self, path: str) -> dict:
        return await self._tools.execute("model.read", {"path": path})

    async def recall(self, query: str) -> dict:
        return await self._tools.execute("model.recall", {"query": query})

    async def analyze_image(self, image_path: str) -> dict:
        return await self._tools.execute("model.analyze_image", {"image_path": image_path})

    async def analyze_data(self, data_path: str, operation: str = "summary") -> dict:
        return await self._tools.execute("model.analyze_data", {"data_path": data_path, "operation": operation})

    async def generate_image(self, prompt: str, style: str = "realistic") -> dict:
        return await self._tools.execute("model.generate_image", {"prompt": prompt, "style": style})

    async def qa(self, query: str, path: str | None = None) -> dict:
        args = {"query": query}
        if path:
            args["path"] = path
        return await self._tools.execute("model.qa", args)

    async def memory(self, operation: str, content: str, topic: str = "agent") -> dict:
        return await self._tools.execute("model.memory", {"operation": operation, "content": content, "topic": topic})

    async def index(self, path: str = "", extensions: list[str] | None = None, force: bool = False) -> dict:
        args = {}
        if path:
            args["path"] = path
        if extensions:
            args["extensions"] = extensions
        if force:
            args["force"] = force
        return await self._tools.execute("model.index", args)

    async def context(self, query: str, max_files: int = 5, top_k: int = 20) -> dict:
        return await self._tools.execute("model.context", {"query": query, "max_files": max_files, "top_k": top_k})


# ── Compute Domain (model.compute.*) ──────────────────────────────────────────

class ComputeDomain:
    """Execution/scheduling tools: test, lint, benchmark, dispatch, schedule, run, control, checkpoints, analyze."""

    def __init__(self, tools: ToolRegistry):
        self._tools = tools

    async def test(self, paths: list[str] | None = None, fast_only: bool = True, record: bool = False, extra_args: str = "") -> dict:
        args = {}
        if paths:
            args["paths"] = paths
        if fast_only is not None:
            args["fast_only"] = fast_only
        if record:
            args["record"] = record
        if extra_args:
            args["extra_args"] = extra_args
        return await self._tools.execute("compute.test", args)

    async def lint(self, paths: list[str] | None = None, fix: bool = False, python_only: bool = False, frontend_only: bool = False) -> dict:
        args = {}
        if paths:
            args["paths"] = paths
        if fix:
            args["fix"] = fix
        if python_only:
            args["python_only"] = python_only
        if frontend_only:
            args["frontend_only"] = frontend_only
        return await self._tools.execute("compute.lint", args)

    async def benchmark(self, name: str, args: str = "") -> dict:
        return await self._tools.execute("compute.benchmark", {"name": name, "args": args})

    async def status(self, limit: int = 10) -> dict:
        return await self._tools.execute("compute.status", {"limit": limit})

    async def run(self, command: str, timeout: int = 120, cwd: str | None = None) -> dict:
        args = {"command": command}
        if timeout != 120:
            args["timeout"] = timeout
        if cwd:
            args["cwd"] = cwd
        return await self._tools.execute("compute.run", args)

    async def execute(self, language: str, code: str) -> dict:
        return await self._tools.execute("model.execute", {"language": language, "code": code})

    async def dispatch(self, task_type: str, payload: dict, priority: str = "NORMAL", dependencies: list[str] | None = None, timeout: int = 300) -> dict:
        return await self._tools.execute("compute.dispatch", {
            "task_type": task_type,
            "payload": payload,
            "priority": priority,
            "dependencies": dependencies or [],
            "timeout": timeout,
        })

    async def schedule(self, agent_id: str | None, prompt: str, schedule_seconds: int = 300, mode: str = "agent", members: list[str] | None = None, context: str = "", enabled: bool = True) -> dict:
        args = {"prompt": prompt, "schedule_seconds": schedule_seconds, "mode": mode, "enabled": enabled}
        if agent_id:
            args["agent_id"] = agent_id
        if members:
            args["members"] = members
        if context:
            args["context"] = context
        return await self._tools.execute("compute.schedule", args)

    async def routines(self) -> dict:
        return await self._tools.execute("compute.routines", {})

    async def run_routine(self, routine_id: str) -> dict:
        return await self._tools.execute("compute.run_routine", {"routine_id": routine_id})

    async def list(self, status: str | None = None, limit: int = 50) -> dict:
        args = {}
        if status:
            args["status"] = status
        if limit != 50:
            args["limit"] = limit
        return await self._tools.execute("compute.list", args)

    async def cancel(self, task_id: str) -> dict:
        return await self._tools.execute("compute.cancel", {"task_id": task_id})

    async def control(self, run_id: str, action: str) -> dict:
        return await self._tools.execute("compute.control", {"run_id": run_id, "action": action})

    async def checkpoints(self, action: str, run_id: str | None = None, keep_last_n: int = 5, checkpoint_ids: list[str] | None = None) -> dict:
        args = {"action": action}
        if run_id:
            args["run_id"] = run_id
        if keep_last_n != 5:
            args["keep_last_n"] = keep_last_n
        if checkpoint_ids:
            args["checkpoint_ids"] = checkpoint_ids
        return await self._tools.execute("compute.checkpoints", args)

    async def profile_memory(self, command: str, duration_seconds: int = 60) -> dict:
        return await self._tools.execute("compute.profile_memory", {"command": command, "duration_seconds": duration_seconds})

    async def analyze_dependencies(self, path: str = "", depth: int = 3, format: str = "tree") -> dict:
        args = {}
        if path:
            args["path"] = path
        if depth != 3:
            args["depth"] = depth
        if format != "tree":
            args["format"] = format
        return await self._tools.execute("compute.analyze_dependencies", args)

    async def find_callers(self, function_name: str, file_pattern: str = "*.py") -> dict:
        return await self._tools.execute("compute.find_callers", {"function_name": function_name, "file_pattern": file_pattern})

    async def detect_circular_imports(self, path: str = "") -> dict:
        args = {}
        if path:
            args["path"] = path
        return await self._tools.execute("compute.detect_circular_imports", args)


# ── Operate Domain (model.operate.*) ──────────────────────────────────────────

class OperateDomain:
    """Control/monitoring tools: health, logs, services, diagnose, deploy, monitor, heal, audit."""

    def __init__(self, tools: ToolRegistry):
        self._tools = tools

    async def health(self, include_gpu: bool = True) -> dict:
        return await self._tools.execute("operate.health", {"include_gpu": include_gpu})

    async def logs(self, source: str, lines: int = 100, follow: bool = False) -> dict:
        return await self._tools.execute("operate.logs", {"source": source, "lines": lines, "follow": follow})

    async def services(self, services: list[str] | None = None) -> dict:
        args = {}
        if services:
            args["services"] = services
        return await self._tools.execute("operate.services", args)

    async def diagnose(self, error_text: str, context: str = "") -> dict:
        return await self._tools.execute("operate.diagnose", {"error_text": error_text, "context": context})

    async def processes(self, pattern: str, detail: bool = False) -> dict:
        return await self._tools.execute("operate.processes", {"pattern": pattern, "detail": detail})

    async def network(self, host: str, port: int | None = None, http_path: str = "", timeout: int = 10) -> dict:
        args = {"host": host}
        if port:
            args["port"] = port
        if http_path:
            args["http_path"] = http_path
        if timeout != 10:
            args["timeout"] = timeout
        return await self._tools.execute("operate.network", args)

    async def gpu(self, duration_seconds: int = 10, interval_seconds: int = 1, gpu_indices: list[int] | None = None) -> dict:
        args = {"duration_seconds": duration_seconds, "interval_seconds": interval_seconds}
        if gpu_indices:
            args["gpu_indices"] = gpu_indices
        return await self._tools.execute("operate.gpu", args)

    async def memory_snapshot(self, include_processes: bool = True, top_n: int = 10) -> dict:
        return await self._tools.execute("operate.memory_snapshot", {"include_processes": include_processes, "top_n": top_n})

    async def deploy(self, service: str, method: str = "docker", image: str = "", config: dict | None = None, replicas: int = 1) -> dict:
        args = {"service": service, "method": method}
        if image:
            args["image"] = image
        if config:
            args["config"] = config
        if replicas != 1:
            args["replicas"] = replicas
        return await self._tools.execute("operate.deploy", args)

    async def rollback(self, service: str, method: str = "docker", target_version: str = "previous") -> dict:
        return await self._tools.execute("operate.rollback", {"service": service, "method": method, "target_version": target_version})

    async def scale(self, service: str, replicas: int, method: str = "docker") -> dict:
        return await self._tools.execute("operate.scale", {"service": service, "replicas": replicas, "method": method})

    async def monitor(self, run_id: str = "all", include_metrics: bool = True) -> dict:
        return await self._tools.execute("operate.monitor", {"run_id": run_id, "include_metrics": include_metrics})

    async def audit(self, since: str = "24h", include: list[str] | None = None) -> dict:
        args = {"since": since}
        if include:
            args["include"] = include
        return await self._tools.execute("operate.audit", args)

    async def drift(self, env_a: str, env_b: str, config_paths: list[str] | None = None) -> dict:
        args = {"env_a": env_a, "env_b": env_b}
        if config_paths:
            args["config_paths"] = config_paths
        return await self._tools.execute("operate.drift", args)

    async def deployments(self, service: str = "", limit: int = 20) -> dict:
        args = {}
        if service:
            args["service"] = service
        if limit != 20:
            args["limit"] = limit
        return await self._tools.execute("operate.deployments", args)

    async def heal_rule(self, name: str, condition: dict, action: dict, cooldown_seconds: int = 300, enabled: bool = True) -> dict:
        return await self._tools.execute("operate.heal_rule", {
            "name": name,
            "condition": condition,
            "action": action,
            "cooldown_seconds": cooldown_seconds,
            "enabled": enabled,
        })

    async def heal_rules(self) -> dict:
        return await self._tools.execute("operate.heal_rules", {})

    async def heal(self) -> dict:
        return await self._tools.execute("operate.heal", {})
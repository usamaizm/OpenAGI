"""Bounded plan/act/observe loop over explicitly allowlisted tools."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .memory import SQLiteMemory
from .planning import PlanReport, PlanStep, execute_plan as execute_tool_plan, validate_plan
from .world_model import WorldModel
from .forecasting import Forecast, ForecastStore
from .models import LanguageModel, model_from_env
from .tools import ToolRegistry, default_tools


@dataclass
class AgentConfig:
    system_identity: str = (
        "You are an experimental general-purpose reasoning system. "
        "State assumptions, distinguish evidence from speculation, and report uncertainty."
    )
    max_memory_items: int = 6
    memory_enabled: bool = True
    max_tool_calls: int = 3


@dataclass
class AgentResult:
    task: str
    response: str
    confidence: float
    memories_used: int
    tool_results: list[dict[str, str]] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    verification: str | None = None
    verified: bool | None = None


class Agent:
    """Research scaffold with bounded tool-mediated plan/observe cycles."""

    def __init__(
        self,
        model: LanguageModel | None = None,
        memory: SQLiteMemory | None = None,
        tools: ToolRegistry | None = None,
        config: AgentConfig | None = None,
        world_model: WorldModel | None = None,
        verifier: LanguageModel | None = None,
        forecast_store: ForecastStore | None = None,
    ) -> None:
        self.model = model if model is not None else model_from_env()
        self.verifier = verifier
        self.memory = memory if memory is not None else SQLiteMemory()
        self.forecast_store = (
            forecast_store if forecast_store is not None
            else ForecastStore(self.memory.path)
        )
        self.world_model = (
            world_model if world_model is not None
            else WorldModel(self.memory.path)
        )
        self.tools = tools or default_tools()
        self.config = config or AgentConfig()
        if self.config.max_tool_calls < 0:
            raise ValueError("max_tool_calls must not be negative")
        if self.config.max_memory_items < 0:
            raise ValueError("max_memory_items must not be negative")

    def predict_outcome(self, question: str, *, evidence: str = "") -> Forecast:
        """Make and persist a probabilistic prediction for later resolution."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must not be empty")
        if not isinstance(evidence, str):
            raise ValueError("evidence must be a string")
        prompt = (
            f"Prediction question: {question.strip()}\\nAvailable evidence: {evidence}\\n"
            "Estimate the probability that the proposition will be true. "
            "Return ONLY JSON with exactly these keys: probability (number from 0 to 1), "
            "rationale (string). Do not claim certainty without evidence."
        )
        raw = self.model.generate(
            self.config.system_identity + " Make calibrated probabilistic forecasts.",
            prompt,
        ).text.strip()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("model returned invalid forecast JSON") from exc
        if not isinstance(payload, dict) or set(payload) != {"probability", "rationale"}:
            raise ValueError("forecast must contain only probability and rationale")
        if (isinstance(payload["probability"], bool)
                or not isinstance(payload["probability"], (int, float))
                or not isinstance(payload["rationale"], str)
                or not payload["rationale"].strip()):
            raise ValueError("forecast probability and rationale have invalid types")
        forecast_id = self.forecast_store.create(
            question=question.strip(), probability=payload["probability"],
            rationale=payload["rationale"], source=type(self.model).__name__,
        )
        return self.forecast_store.get(forecast_id)

    def resolve_prediction(self, forecast_id: int, outcome: bool) -> Forecast:
        """Record an observed outcome exactly once for later calibration."""
        return self.forecast_store.resolve(forecast_id, outcome)

    def _plan(self, task: str, memory_context: str) -> dict:
        names = [item["name"] for item in self.tools.describe()]
        system = (
            self.config.system_identity
            + " When a listed tool is useful, respond ONLY with JSON "
            '{"tool":"name","argument":"string"}. Otherwise respond ONLY with '
            '{"tool":null,"argument":""}. Never request an unlisted tool.'
        )
        prompt = (
            f"Task: {task}\nRelevant experience:\n{memory_context}\n"
            f"Allowlisted tools: {names}\nChoose at most one useful tool call."
        )
        raw = self.model.generate(system, prompt).text.strip()
        try:
            plan = json.loads(raw)
        except json.JSONDecodeError:
            return {"tool": None, "argument": ""}
        if not isinstance(plan, dict):
            return {"tool": None, "argument": ""}
        name, argument = plan.get("tool"), plan.get("argument", "")
        if name is None:
            return {"tool": None, "argument": ""}
        if not isinstance(name, str) or not isinstance(argument, str):
            return {"tool": None, "argument": ""}
        return {"tool": name, "argument": argument}

    def propose_plan(self, task: str, *, max_steps: int = 16) -> tuple[PlanStep, ...]:
        """Ask the model for a structured plan, then validate it without executing."""
        task = task.strip()
        if not task:
            raise ValueError("Task must not be empty")
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        available = self.tools.describe()
        system = (
            self.config.system_identity
            + " Produce ONLY JSON with shape "
            + '{"steps":[{"id":"step-id","tool":"allowlisted-name",'
            + '"argument":"string","depends_on":["earlier-step-id"]}]} . '
            + "Use only listed tools. Use an empty steps array when no tool is needed. "
            + "Do not include markdown or extra keys."
        )
        prompt = (
            f"Task: {task}\nMaximum steps: {max_steps}\n"
            f"Allowlisted tools: {json.dumps(available, sort_keys=True)}"
        )
        raw = self.model.generate(system, prompt).text.strip()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("model returned invalid plan JSON") from exc
        if not isinstance(payload, dict) or set(payload) != {"steps"}:
            raise ValueError("plan response must contain only a steps array")
        if not isinstance(payload["steps"], list):
            raise ValueError("plan steps must be an array")
        known_tools = {item["name"] for item in available}
        steps = []
        for item in payload["steps"]:
            if not isinstance(item, dict) or set(item) != {
                "id", "tool", "argument", "depends_on"
            }:
                raise ValueError("each proposed step must contain id, tool, argument, and depends_on")
            if not isinstance(item["depends_on"], list):
                raise ValueError("step dependencies must be an array")
            if not isinstance(item["tool"], str) or item["tool"] not in known_tools:
                raise ValueError(f"proposed tool is not allowlisted: {item['tool']}")
            steps.append(PlanStep(
                step_id=item["id"],
                tool=item["tool"],
                argument=item["argument"],
                depends_on=tuple(item["depends_on"]),
            ))
        return validate_plan(steps, max_steps=max_steps)

    def run_plan(
        self, steps: list[PlanStep] | tuple[PlanStep, ...], *,
        max_steps: int = 16, record_experience: bool = True,
    ) -> PlanReport:
        """Execute a validated plan and persist successful tool observations."""
        report = execute_tool_plan(self.tools, steps, max_steps=max_steps)
        if self.config.memory_enabled and record_experience and hasattr(self.memory, "record_observation"):
            for result in report.results:
                if result.status == "succeeded":
                    self.memory.record_observation(
                        task="structured plan", tool=result.tool,
                        argument=result.argument, observation=result.output,
                        metadata={"status": result.status, "plan_step": result.step_id},
                    )
        return report

    def run(self, task: str, *, record_experience: bool = True) -> AgentResult:
        task = task.strip()
        if not task:
            raise ValueError("Task must not be empty")

        episodes = (
            self.memory.recall(task, self.config.max_memory_items)
            if self.config.memory_enabled else []
        )
        memory_context = "\n".join(
            f"- Previous task: {e['task']}\n  Outcome: {e['outcome'][:500]}"
            for e in episodes
        ) or "No relevant prior episodes."
        prior_observations = (
            self.memory.recall_observations(task, self.config.max_memory_items)
            if self.config.memory_enabled and hasattr(self.memory, "recall_observations")
            else []
        )
        observation_context = "\n".join(
            f"- Prior observation from tool {item['tool']} "
            f"({item['argument']}): {item['observation'][:500]} "
            f"[observation record {item['id']}]"
            for item in prior_observations
        ) or "No prior environment observations."
        memory_context += "\nPrior sourced observations (verify before relying):\n" + observation_context
        lessons = (
            self.memory.recall_lessons(task, self.config.max_memory_items)
            if self.config.memory_enabled and hasattr(self.memory, "recall_lessons")
            else []
        )
        lesson_context = "\n".join(
            f"- Validated lesson for {item['capability']}: {item['lesson']} "
            f"(evidence: {item['evidence']}; validated by: {item['source']})"
            for item in lessons
        ) or "No externally validated lessons match this task."
        memory_context += "\nExternally validated lessons (prefer these over guesses):\n" + lesson_context
        world_facts = (
            self.world_model.recall(task, self.config.max_memory_items)
            if self.config.memory_enabled else []
        )
        world_context = "\\n".join(
            f"- {fact.subject} {fact.relation} {fact.object} "
            f"[source: {fact.source}; confidence metadata: {fact.confidence:.2f}]"
            for fact in world_facts
        ) or "No relevant sourced world-state claims."
        memory_context += "\\nSourced relational world-state claims (not ground truth):\\n" + world_context
        tool_results: list[dict[str, str]] = []
        limitations: list[str] = []

        # Each cycle gets a fresh model decision; execution remains allowlisted
        # and bounded. Repeating an identical action cannot create new evidence,
        # so stop instead of spending the remaining budget on duplicate work.
        attempted_actions: set[tuple[str, str]] = set()
        for _ in range(self.config.max_tool_calls):
            plan = self._plan(task, memory_context)
            if plan["tool"] is None:
                break
            action = (plan["tool"], plan["argument"])
            if action in attempted_actions:
                limitations.append(
                    "The planner repeated an identical tool call; execution stopped."
                )
                break
            attempted_actions.add(action)
            try:
                output = self.tools.execute(plan["tool"], plan["argument"])
            except (KeyError, ValueError, ArithmeticError) as exc:
                tool_results.append({
                    "name": plan["tool"], "argument": plan["argument"],
                    "result": f"Tool error: {exc}",
                })
                limitations.append("A requested tool failed; its output was not trusted.")
                break
            tool_results.append({
                "name": plan["tool"], "argument": plan["argument"], "result": output,
            })
            if (self.config.memory_enabled and record_experience
                    and hasattr(self.memory, "record_observation")):
                self.memory.record_observation(
                    task=task, tool=plan["tool"], argument=plan["argument"],
                    observation=output,
                    metadata={"status": "tool_returned", "source": "allowlisted_tool"},
                )
            memory_context += (
                f"\nTool observation ({plan['tool']}): {output[:1000]}"
            )

        available = "\n".join(
            f"- {item['name']}: {item['description']}" for item in self.tools.describe()
        ) or "No tools available."
        observations = "\n".join(
            f"- {item['name']}({item['argument']}) => {item['result']}"
            for item in tool_results
        ) or "No tools used."
        prompt = (
            f"USER TASK:\n{task}\n\nRELEVANT EXPERIENCE:\n{memory_context}"
            f"\n\nAVAILABLE TOOLS:\n{available}\n\nTOOL OBSERVATIONS:\n{observations}"
            "\n\nProvide the best answer grounded in the observations. "
            "Explain uncertainty and what would verify the result."
        )
        response = self.model.generate(self.config.system_identity, prompt)
        verification = None
        verified = None
        if self.verifier is not None:
            verification_prompt = (
                f"Task:\n{task}\nCandidate answer:\n{response.text}\n"
                f"Tool observations:\n{observations}\n"
                "Review factual support and task completion. Return ONLY JSON with "
                'shape {"supported":true,"issues":["specific issue"]}. '
                "Treat missing evidence as uncertainty; do not infer facts."
            )
            try:
                review = json.loads(self.verifier.generate(
                    "You are an independent skeptical reviewer, not a source of truth.",
                    verification_prompt,
                ).text.strip())
                if (not isinstance(review, dict) or set(review) != {"supported", "issues"}
                        or not isinstance(review["supported"], bool)
                        or not isinstance(review["issues"], list)
                        or any(not isinstance(item, str) for item in review["issues"])):
                    raise ValueError("invalid verifier response schema")
                verified = review["supported"] and not review["issues"]
                verification = "; ".join(review["issues"]) or (
                    "No specific issue identified by the reviewer."
                )
                if not verified:
                    limitations.append(
                        "A separate model reviewer flagged concerns; its review is fallible."
                    )
            except (ValueError, TypeError, json.JSONDecodeError):
                verification = "Reviewer returned an invalid or unreadable assessment."
                limitations.append(
                    "Independent model review failed; answer remains unverified."
                )
        if response.confidence < 0.5:
            limitations.append("Confidence is not independently calibrated; verify important claims.")
        if type(self.model).__name__ == "OfflineModel":
            limitations.append("OfflineModel is a placeholder baseline, not a capable reasoning model.")
        if self.config.memory_enabled and record_experience:
            self.memory.remember(
                task, response.text,
                {"confidence": response.confidence, "model": type(self.model).__name__,
                 "tool_calls": len(tool_results)},
            )
        return AgentResult(
            task=task, response=response.text,
            confidence=max(0.0, min(1.0, response.confidence)),
            memories_used=len(episodes), tool_results=tool_results,
            limitations=limitations, verification=verification, verified=verified,
        )

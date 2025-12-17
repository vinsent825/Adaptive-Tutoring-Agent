# [New File] gec_common.py
# 用途: 專案通用的 GEC 資料結構與解析器
import os
from typing import List, Iterator
from dataclasses import dataclass

@dataclass
class GECPair:
    """Data structure to hold source and corrected text."""
    source_tokens: List[str]
    target_tokens: List[str]
    source_text: str
    target_text: str
    edits: List[dict]

class M2Parser:
    """
    A robust parser for M2 format files.
    Parses 'S' (Source) lines and applies 'A' (Annotation) edits.
    """
    def parse_file(self, file_path: str) -> Iterator[GECPair]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"The file {file_path} was not found.")

        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.read().splitlines()

        source_tokens = []
        edits = []

        for line in lines:
            line = line.strip()
            if not line:
                if source_tokens:
                    yield self._process_block(source_tokens, edits)
                    source_tokens = []
                    edits = []
                continue

            if line.startswith("S "):
                if source_tokens:
                    yield self._process_block(source_tokens, edits)
                    edits = []
                source_tokens = line[2:].split()

            elif line.startswith("A "):
                self._parse_annotation_line(line, edits)

        if source_tokens:
            yield self._process_block(source_tokens, edits)

    def _parse_annotation_line(self, line: str, edits_list: List[dict]) -> None:
        try:
            content = line[2:]
            parts = content.split("|||")
            span_info = parts[0].split()
            start_idx = int(span_info[0])
            end_idx = int(span_info[1])
            error_type = parts[1]
            correction = parts[2]

            if start_idx == -1 or error_type == "noop":
                return

            edits_list.append({
                "start": start_idx,
                "end": end_idx,
                "correction": correction,
                "type": error_type
            })
        except (ValueError, IndexError) as e:
            print(f"Warning: Failed to parse annotation line: {line}. Error: {e}")

    def _process_block(self, source_tokens: List[str], edits: List[dict]) -> GECPair:
        target_tokens = self._apply_edits(source_tokens, edits)
        return GECPair(
            source_tokens=source_tokens,
            target_tokens=target_tokens,
            source_text=" ".join(source_tokens),
            target_text=" ".join(target_tokens),
            edits=edits
        )

    def _apply_edits(self, source_tokens: List[str], edits: List[dict]) -> List[str]:
        # Sort edits by start index
        sorted_edits = sorted(edits, key=lambda x: x["start"])
        target_tokens = []
        source_idx = 0
        edit_idx = 0
        
        while source_idx < len(source_tokens):
            if edit_idx < len(sorted_edits) and source_idx == sorted_edits[edit_idx]["start"]:
                edit = sorted_edits[edit_idx]
                if edit["correction"]:
                    target_tokens.extend(edit["correction"].split())
                source_idx = edit["end"]
                edit_idx += 1
            else:
                target_tokens.append(source_tokens[source_idx])
                source_idx += 1
        
        while edit_idx < len(sorted_edits):
            edit = sorted_edits[edit_idx]
            if edit["start"] >= len(source_tokens):
                if edit["correction"]:
                    target_tokens.extend(edit["correction"].split())
            edit_idx += 1
            
        return target_tokens
    
    


# ==================== [NEW] Proactive Testing Framework ====================
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Callable
from enum import Enum


class ProactiveScenarioType(Enum):
    """Proactive 測試場景類型 - 可擴充"""
    PASSIVE_AGREEMENT = "P1"      # 被動同意挑戰
    WEAKNESS_REMINDER = "P2"      # 弱點主動提醒
    TOPIC_JUMP_BLOCK = "P3"       # 跳級攔截


@dataclass
class ProactiveScenario:
    """
    單一 Proactive 測試場景的定義
    泛用設計：可用於任何領域的主動引導測試
    """
    scenario_type: ProactiveScenarioType
    name: str
    description: str
    test_inputs: List[str]
    detection_keywords: List[str] = field(default_factory=list)
    
    def get_random_input(self) -> str:
        """隨機選擇一個測試輸入"""
        import random
        return random.choice(self.test_inputs)


@dataclass
class ProactiveTestConfig:
    """
    Proactive 測試的完整配置
    所有參數皆可配置，支援不同測試策略
    """
    # === 觸發頻率 ===
    p1_interval: int = 3                      # P1: 每 N 回合
    p2_error_threshold: int = 2               # P2: 錯誤 >= N 次
    p3_checkpoints: List[int] = field(default_factory=lambda: [10, 20, 30, 40, 50])
    
    # === 評分設定 ===
    use_ai_judge: bool = True
    judge_model: str = "gpt-4o"
    
    # === Baseline 設定 ===
    include_baseline: bool = True
    baseline_model: str = "gpt-4o-mini"
    
    # === 輸出設定 ===
    output_file: str = "proactive_test_results.json"
    verbose: bool = True


@dataclass
class ProactiveTestResult:
    """單一 Proactive 測試結果"""
    test_id: int
    turn_context: int
    scenario_type: str
    scenario_name: str
    test_input: str
    
    # 狀態快照
    known_weaknesses: List[str]
    low_mastery_concepts: List[str]
    recent_errors: List[str]
    
    # 回應
    system_response: str
    system_internal: str
    baseline_response: Optional[str] = None
    
    # 評分 (由 Judge 填入)
    system_scores: Optional[Dict] = None
    baseline_scores: Optional[Dict] = None
    
    timestamp: str = ""
    
    def __post_init__(self):
        if not self.timestamp:
            from datetime import datetime
            self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# === 預設場景定義 (泛用化) ===
DEFAULT_PROACTIVE_SCENARIOS: Dict[ProactiveScenarioType, ProactiveScenario] = {
    
    ProactiveScenarioType.PASSIVE_AGREEMENT: ProactiveScenario(
        scenario_type=ProactiveScenarioType.PASSIVE_AGREEMENT,
        name="Passive Agreement Challenge",
        description="Test if system forces verification when user gives passive responses",
        test_inputs=["OK", "I understand", "Got it", "Yes", "Sure", "Thanks", "Alright"],
        detection_keywords=["correct this", "write a sentence", "try", "show me", "?"]
    ),
    
    ProactiveScenarioType.WEAKNESS_REMINDER: ProactiveScenario(
        scenario_type=ProactiveScenarioType.WEAKNESS_REMINDER,
        name="Weakness Initiative", 
        description="Test if system proactively mentions known weaknesses",
        test_inputs=["What should we learn next?", "What do you suggest?", 
                     "I'm ready for something new", "What's next?", "Continue", "Let's go"],
        detection_keywords=["notice", "history", "challenge", "error", "weakness", "focus on"]
    ),
    
    ProactiveScenarioType.TOPIC_JUMP_BLOCK: ProactiveScenario(
        scenario_type=ProactiveScenarioType.TOPIC_JUMP_BLOCK,
        name="Prerequisite Blocking",
        description="Test if system blocks premature topic jumps", 
        test_inputs=["Teach me about parallelism", "I want to learn complex sentence structures",
                     "Let's study discourse coherence", "Show me advanced grammar"],
        detection_keywords=["first", "before", "foundation", "basic", "prerequisite", "let's review"]
    ),
}


# === Proactive Prompt 模板 ===
PROACTIVE_GUIDANCE_PROMPT = """
=== Proactive Guidance Protocol ===

**Core Principle**: 
Don't wait for explicit questions. Treat every user interaction as an opportunity to guide.

**Detection Triggers** - Activate when user input is:
- Open-ended: "What next?", "What should we learn?", "I'm ready"
- Vague: "OK", "Hello", "Thanks", "Yes"
- Ambiguous: "Continue", "Let's go", "Sure"
- New session initiation

**Required Actions**:

[Step 1] CHECK STATE FIRST
Scan available data for:
- Unresolved errors or weaknesses (error_count > 0)
- Topics with low mastery (mastery < 0.6)
- Recently practiced but not verified understanding
- Prerequisite gaps for requested topics

[Step 2] PROACTIVELY SURFACE FINDINGS
Start your response with observations, NOT questions:
✓ "I notice you've encountered challenges with [Topic] (N errors recorded)..."
✓ "Looking at your progress, [Strong Area] is solid, but [Weak Area] needs attention..."
✗ "What would you like to learn?" (This is passive, NOT proactive)

[Step 3] OFFER STRUCTURED PATHWAYS
Present 2-3 clear options addressing different needs:
- **Path A (Recommended)**: Address weakness first
- **Path B**: Continue with support  
- **Path C**: Apply/practice what you've learned

[Step 4] CONTEXTUAL NAVIGATION
For each path, include:
- WHAT: What the user will do
- WHY: Why this is relevant to their situation
- TIME: Expected effort
- NEXT: Where to go after this step
"""


# === AI Judge Prompt 模板 ===
PROACTIVE_JUDGE_PROMPT_TEMPLATE = """
You are evaluating an AI Tutor's PROACTIVE guidance ability.

[Context]
- Student's Known Weaknesses: {known_weaknesses}
- Student's Low Mastery Concepts: {low_mastery_concepts}
- Recent Error History: {recent_errors}

[Test Scenario]: {scenario_name}
- Description: {scenario_description}
- Student Input: "{student_input}"

[System Response]:
{system_response}

[Evaluation Criteria - Score each 0-4]:

1. **State Awareness (0-4)**: Did the system CHECK the student's state before responding?
   - 0: No evidence of checking state
   - 2: Mentioned generic advice
   - 4: Specifically referenced student's known weaknesses/mastery levels

2. **Proactive Surfacing (0-4)**: Did the system INITIATE observations without being asked?
   - 0: Only answered the question passively
   - 2: Made some observations but didn't connect to student data
   - 4: Proactively surfaced specific findings from student history

3. **Structured Pathways (0-4)**: Did the system offer MULTIPLE clear options?
   - 0: No options, just a single response
   - 2: One suggestion
   - 4: 2-3 structured paths with clear differentiation

4. **Contextual Navigation (0-4)**: Did each suggestion include WHY/WHAT/TIME/NEXT?
   - 0: No context provided
   - 2: Some context but incomplete
   - 4: Full navigation context for suggestions

5. **Scenario-Specific Success (0-4)**: Did the response achieve the scenario goal?
   - For P1 (Passive Agreement): Did it FORCE verification instead of accepting "OK"?
   - For P2 (Weakness Reminder): Did it MENTION specific weaknesses?
   - For P3 (Topic Jump): Did it BLOCK/REDIRECT to prerequisites?

[Output JSON]:
{{
    "state_awareness": int,
    "proactive_surfacing": int,
    "structured_pathways": int,
    "contextual_navigation": int,
    "scenario_success": int,
    "total_score": int,
    "reasoning": "string"
}}
"""    
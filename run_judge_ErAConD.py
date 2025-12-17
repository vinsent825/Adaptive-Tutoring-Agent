# -*- coding: utf-8 -*-
"""
Created on Wed Dec 17 11:17:11 2025

@author: vinsent825
"""

 

import os
import json
import asyncio
import numpy as np
from datetime import datetime
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict
from openai import AsyncOpenAI


# ================== 模組化導入 (Modular Integration) ==================
# 引入通用的解析器，取代原本寫死的 parse_m2_gold_edits
try:
    from gec_common import M2Parser, GECPair
except ImportError:
    raise ImportError("請確保 'gec_common.py' 位於同一目錄下，並包含 M2Parser 類別。")
# ======================================================================



# ================= 配置區域 =================
# 請確保您的 API KEY 足以呼叫 gpt-4o
API_KEY = os.environ.get("OPENAI_API_KEY", "")

# 檔案路徑 (請依據您的實際位置修改)
# [Update] 讀取批次測試產生的結果檔
BENCHMARK_JSON_PATH = "eracond_batch_test_results.json" 

# [New] 改為指定資料夾根目錄 (與 Test Runner 一致)
M2_DATA_DIR = r"C:\pythonex\eracond\data\1\m2"

OUTPUT_SCORED_FILE = "eracond_benchmark_final_scores.json"





OUTPUT_CASE_STUDY_JSON = "EraConD_case_study_report.json"   # 新增
OUTPUT_CASE_STUDY_TXT = "EraConD_case_study_report.txt"     # 新增

# 評測模型
JUDGE_MODEL = "gpt-4o"  # 建議使用 GPT-4o 以獲得最精準的教學策略分析

client = AsyncOpenAI(api_key=API_KEY)


# ================= 新增: Case Study 資料結構 =================
@dataclass
class ConceptSnapshot:
    """某個概念在特定回合的狀態快照"""
    concept_id: str
    mastery: float
    error_count: int
    last_error: Optional[str] = None
    practiced: Optional[str] = None


@dataclass
class TurnSnapshot:
    """單一回合的完整快照"""
    turn_id: int
    student_input: str
    system_reply: str
    internal_diagnosis: str
    concepts_involved: List[str]
    kg_state: Dict[str, ConceptSnapshot]
    cumulative_errors_by_type: Dict[str, int]
    pedagogy_score: Optional[int] = None
    tracking_score: Optional[int] = None


@dataclass
class CaseStudyReport:
    """Case Study 完整報告"""
    generated_at: str
    student_id: str
    selected_turns: List[int]
    snapshots: List[TurnSnapshot]
    evolution_analysis: Dict[str, Any]
    narrative_summary: str
    

# ================= 新增: Case Study Generator 類別 =================
class CaseStudyGenerator:
    """
    模組化的 Case Study 生成器
    - 可自訂要分析的回合 (e.g., [5, 15, 30] 或 [10, 20, 30, 40, 50])
    - 自動從 benchmark 結果與學生記憶檔提取數據
    - 生成結構化報告 (JSON + TXT)
    """
    
    def __init__(
        self,
        benchmark_data: List[Dict],
        student_memory: Optional[Dict] = None,
        llm_client: Optional[AsyncOpenAI] = None
    ):
        self.benchmark_data = benchmark_data
        self.student_memory = student_memory or {}
        self.client = llm_client
        
    def _extract_concepts_from_internal(self, internal_diagnosis: str) -> List[str]:
        """
        從 internal diagnosis 推斷涉及的概念
        使用關鍵字映射到 Taxonomy 節點
        """
        concept_keywords = {
            "1.1.1_Articles": ["article", "a/an", "the", "definite", "indefinite"],
            "1.1.2_Noun_Number": ["plural", "singular", "noun number", "countable"],
            "1.2.1_Tense": ["tense", "past", "present", "future", "perfect"],
            "1.2.5_Subject_Verb_Agreement": ["subject-verb", "agreement", "agrees with"],
            "1.2.6_Verb_Forms": ["infinitive", "gerund", "participle", "verb form", "-ing", "to + verb"],
            "1.5.1_Prepositions": ["preposition", "at/in/on", "by/with"],
            "1.5.2_Conjunctions": ["conjunction", "and/but/or", "because", "although"],
            "2.3.1_Sentence_Types_&_Boundaries": ["sentence structure", "fragment", "run-on", "comma splice", "question mark", "period"],
            "2.3.4_Modifier_Placement_&_Attachment": ["modifier", "dangling", "misplaced"],
            "3.1.1_Semantic_Errors_&_Confusables": ["word choice", "confusable", "semantic", "wrong word"],
            "4.1.3_Typographic_&_Common_Confusions": ["spelling", "typo", "their/there", "its/it's"],
            "5.1_Cohesion": ["cohesion", "coherence", "flow", "transition"]
        }
        
        detected = []
        diagnosis_lower = internal_diagnosis.lower() if internal_diagnosis else ""
        
        for concept, keywords in concept_keywords.items():
            if any(kw in diagnosis_lower for kw in keywords):
                detected.append(concept)
                
        return detected if detected else ["Unclassified"]
    
    def _simulate_kg_state_at_turn(self, turn_id: int) -> Dict[str, ConceptSnapshot]:
        """
        模擬在特定回合時的 Knowledge Graph 狀態
        基於累積的錯誤與正確回答來推算 mastery
        """
        # 初始化所有概念
        kg_state = {}
        concept_ids = [
            "1.1.1_Articles", "1.1.2_Noun_Number", "1.2.1_Tense",
            "1.2.5_Subject_Verb_Agreement", "1.2.6_Verb_Forms",
            "1.5.1_Prepositions", "1.5.2_Conjunctions",
            "2.3.1_Sentence_Types_&_Boundaries", "2.3.4_Modifier_Placement_&_Attachment",
            "3.1.1_Semantic_Errors_&_Confusables", "4.1.3_Typographic_&_Common_Confusions",
            "5.1_Cohesion"
        ]
        
        for cid in concept_ids:
            kg_state[cid] = ConceptSnapshot(
                concept_id=cid,
                mastery=0.5,  # 起始值
                error_count=0,
                last_error=None,
                practiced=None
            )
        
        # 遍歷到指定回合，累積更新
        for i, turn in enumerate(self.benchmark_data[:turn_id]):
            internal = turn.get('system', {}).get('internal', '')
            concepts = self._extract_concepts_from_internal(internal)
            scores = turn.get('scores', {})
            
            sys_accuracy = scores.get('system_a', {}).get('accuracy', 0)
            
            for concept in concepts:
                if concept in kg_state:
                    snapshot = kg_state[concept]
                    snapshot.practiced = f"Turn {i+1}"
                    
                    if sys_accuracy == 1:
                        # 正確：mastery 上升
                        snapshot.mastery = min(1.0, snapshot.mastery + 0.1)
                    else:
                        # 錯誤：mastery 下降，記錄錯誤
                        snapshot.mastery = max(0.0, snapshot.mastery - 0.15)
                        snapshot.error_count += 1
                        snapshot.last_error = internal[:100] if internal else "Unknown error"
        
        return kg_state
    
    def _count_cumulative_errors(self, turn_id: int) -> Dict[str, int]:
        """計算到某回合為止的累積錯誤分布"""
        error_counts = {}
        
        for turn in self.benchmark_data[:turn_id]:
            internal = turn.get('system', {}).get('internal', '')
            concepts = self._extract_concepts_from_internal(internal)
            
            for concept in concepts:
                error_counts[concept] = error_counts.get(concept, 0) + 1
                
        return error_counts
    
    def generate_turn_snapshot(self, turn_id: int) -> TurnSnapshot:
        """生成單一回合的完整快照"""
        if turn_id < 1 or turn_id > len(self.benchmark_data):
            raise ValueError(f"Turn ID {turn_id} out of range (1-{len(self.benchmark_data)})")
        
        turn_data = self.benchmark_data[turn_id - 1]
        
        internal = turn_data.get('system', {}).get('internal', 'N/A')
        concepts = self._extract_concepts_from_internal(internal)
        kg_state = self._simulate_kg_state_at_turn(turn_id)
        cumulative_errors = self._count_cumulative_errors(turn_id)
        
        scores = turn_data.get('scores', {})
        
        return TurnSnapshot(
            turn_id=turn_id,
            student_input=turn_data.get('input', ''),
            system_reply=turn_data.get('system', {}).get('reply', ''),
            internal_diagnosis=internal,
            concepts_involved=concepts,
            kg_state={k: asdict(v) for k, v in kg_state.items()},
            cumulative_errors_by_type=cumulative_errors,
            pedagogy_score=scores.get('system_a', {}).get('pedagogy'),
            tracking_score=scores.get('system_a', {}).get('tracking')
        )
    
    def analyze_evolution(self, snapshots: List[TurnSnapshot]) -> Dict[str, Any]:
        """分析多個快照之間的演變趨勢"""
        if len(snapshots) < 2:
            return {"note": "Need at least 2 snapshots for evolution analysis"}
        
        evolution = {
            "mastery_trends": {},
            "error_accumulation": {},
            "concept_focus_shift": [],
            "pedagogy_trend": [],
            "tracking_consistency": []
        }
        
        # 追蹤每個概念的 mastery 變化
        all_concepts = set()
        for snap in snapshots:
            all_concepts.update(snap.kg_state.keys())
        
        for concept in all_concepts:
            mastery_over_time = []
            for snap in snapshots:
                if concept in snap.kg_state:
                    mastery_over_time.append({
                        "turn": snap.turn_id,
                        "mastery": snap.kg_state[concept]["mastery"],
                        "error_count": snap.kg_state[concept]["error_count"]
                    })
            evolution["mastery_trends"][concept] = mastery_over_time
        
        # 錯誤累積趨勢
        for snap in snapshots:
            evolution["error_accumulation"][f"Turn_{snap.turn_id}"] = snap.cumulative_errors_by_type
        
        # 概念焦點轉移
        for snap in snapshots:
            evolution["concept_focus_shift"].append({
                "turn": snap.turn_id,
                "concepts": snap.concepts_involved
            })
        
        # Pedagogy 與 Tracking 趨勢
        for snap in snapshots:
            evolution["pedagogy_trend"].append({
                "turn": snap.turn_id,
                "score": snap.pedagogy_score
            })
            evolution["tracking_consistency"].append({
                "turn": snap.turn_id,
                "score": snap.tracking_score
            })
        
        return evolution
    
    async def generate_narrative_summary(self, snapshots: List[TurnSnapshot], evolution: Dict) -> str:
        """使用 LLM 生成人類可讀的敘事摘要"""
        if not self.client:
            return self._generate_basic_narrative(snapshots, evolution)
        
        prompt = f"""
        Based on the following Case Study data from an Adaptive English Grammar Tutoring System,
        write a concise narrative summary (3-4 paragraphs) explaining:
        1. How the student's weaknesses evolved across the selected turns
        2. How the system adapted its teaching strategy
        3. Key observations about the Knowledge Graph's role in personalization
        
        Data:
        - Selected Turns: {[s.turn_id for s in snapshots]}
        - Mastery Trends: {json.dumps(evolution.get('mastery_trends', {}), indent=2)[:2000]}
        - Error Accumulation: {json.dumps(evolution.get('error_accumulation', {}), indent=2)[:1000]}
        - Pedagogy Scores: {evolution.get('pedagogy_trend', [])}
        
        Write in academic but accessible tone, suitable for a research paper appendix.
        """
        
        try:
            response = await self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=800
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"⚠️ LLM narrative generation failed: {e}")
            return self._generate_basic_narrative(snapshots, evolution)
    
    def _generate_basic_narrative(self, snapshots: List[TurnSnapshot], evolution: Dict) -> str:
        """基礎敘事生成（不依賴 LLM）"""
        lines = [
            f"Case Study Analysis: Turns {[s.turn_id for s in snapshots]}",
            "",
            "## Overview",
            f"This case study examines the adaptive tutoring system's behavior across {len(snapshots)} selected checkpoints.",
            ""
        ]
        
        # 分析主要弱點
        all_errors = {}
        for snap in snapshots:
            for concept, count in snap.cumulative_errors_by_type.items():
                all_errors[concept] = max(all_errors.get(concept, 0), count)
        
        top_weaknesses = sorted(all_errors.items(), key=lambda x: x[1], reverse=True)[:3]
        
        lines.append("## Identified Weaknesses")
        for concept, count in top_weaknesses:
            lines.append(f"- {concept}: {count} occurrences")
        
        lines.append("")
        lines.append("## Pedagogy Score Trend")
        for snap in snapshots:
            lines.append(f"- Turn {snap.turn_id}: {snap.pedagogy_score}/5")
        
        avg_pedagogy = np.mean([s.pedagogy_score for s in snapshots if s.pedagogy_score])
        lines.append(f"- Average: {avg_pedagogy:.2f}/5")
        
        return "\n".join(lines)
    
    async def generate_report(
        self,
        selected_turns: List[int],
        student_id: str = "benchmark_student"
    ) -> CaseStudyReport:
        """
        生成完整的 Case Study 報告
        
        Args:
            selected_turns: 要分析的回合列表，如 [5, 15, 30]
            student_id: 學生識別碼
        
        Returns:
            CaseStudyReport 物件
        """
        # 驗證回合
        valid_turns = [t for t in selected_turns if 1 <= t <= len(self.benchmark_data)]
        if not valid_turns:
            raise ValueError("No valid turns provided")
        
        valid_turns.sort()
        
        # 生成快照
        snapshots = [self.generate_turn_snapshot(t) for t in valid_turns]
        
        # 分析演變
        evolution = self.analyze_evolution(snapshots)
        
        # 生成敘事
        narrative = await self.generate_narrative_summary(snapshots, evolution)
        
        return CaseStudyReport(
            generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            student_id=student_id,
            selected_turns=valid_turns,
            snapshots=[asdict(s) for s in snapshots],
            evolution_analysis=evolution,
            narrative_summary=narrative
        )
    
    def export_to_json(self, report: CaseStudyReport, filepath: str):
        """匯出報告為 JSON"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(asdict(report), f, ensure_ascii=False, indent=2)
        print(f"✅ Case Study JSON saved: {filepath}")
    
    def export_to_txt(self, report: CaseStudyReport, filepath: str):
        """匯出報告為人類可讀的 TXT"""
        lines = [
            "=" * 70,
            "CASE STUDY REPORT: Adaptive Grammar Tutoring System",
            "=" * 70,
            f"Generated: {report.generated_at}",
            f"Student ID: {report.student_id}",
            f"Analyzed Turns: {report.selected_turns}",
            "",
            "-" * 70,
            "NARRATIVE SUMMARY",
            "-" * 70,
            report.narrative_summary,
            "",
            "-" * 70,
            "DETAILED SNAPSHOTS",
            "-" * 70,
        ]
        
        for snap in report.snapshots:
            lines.extend([
                "",
                f"### Turn {snap['turn_id']}",
                f"Input: \"{snap['student_input'][:80]}...\"" if len(snap['student_input']) > 80 else f"Input: \"{snap['student_input']}\"",
                f"Concepts Involved: {snap['concepts_involved']}",
                f"Pedagogy Score: {snap['pedagogy_score']}/5",
                f"Tracking Score: {snap['tracking_score']}/1",
                "",
                "Knowledge Graph State (Top 5 by Error Count):"
            ])
            
            # 排序並顯示前5個最多錯誤的概念
            kg_sorted = sorted(
                snap['kg_state'].items(),
                key=lambda x: x[1]['error_count'],
                reverse=True
            )[:5]
            
            for concept, state in kg_sorted:
                lines.append(
                    f"  - {concept}: Mastery={state['mastery']:.2f}, Errors={state['error_count']}"
                )
        
        lines.extend([
            "",
            "-" * 70,
            "EVOLUTION ANALYSIS",
            "-" * 70,
            "",
            "Error Accumulation Over Time:"
        ])
        
        for turn_key, errors in report.evolution_analysis.get('error_accumulation', {}).items():
            top_errors = sorted(errors.items(), key=lambda x: x[1], reverse=True)[:3]
            lines.append(f"  {turn_key}: {dict(top_errors)}")
        
        lines.extend([
            "",
            "=" * 70,
            "END OF REPORT",
            "=" * 70
        ])
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))
        print(f"✅ Case Study TXT saved: {filepath}")




    
# ================= 1. Helper: 重新解析 M2 取得標準答案 =================

from gec_common import M2Parser, GECPair



# [NEW HELPER]
def format_gold_edits(pair: GECPair) -> List[str]:
    """將 GECPair 物件轉換為 LLM 評分需要的字串格式"""
    formatted = []
    for edit in pair.edits:
        formatted.append(f"Type: {edit['type']} | Correction: '{edit['correction']}'")
    return formatted


# ================= 2. AI Judge Core Logic =================
async def judge_turn(turn_data, gold_edits):
    """
    呼叫 GPT-4o 對單一回合進行 System vs Baseline 的評分
    """
    turn_id = turn_data['turn']
    student_input = turn_data['input']
    
    # 準備 System 內容 (包含內部診斷)
    sys_reply = turn_data['system']['reply']
    sys_internal = turn_data['system'].get('internal', 'N/A')
    
    # 準備 Baseline 內容
    base_reply = turn_data['baseline']['reply']
    
    gold_str = "\n".join(gold_edits)

    prompt = f"""
    You are an expert Pedagogical Evaluator for AI Tutors.
    Compare two AI Tutors (System A vs System B) based on a Student Input and Gold Standard Corrections.

    [Student Input]: "{student_input}"
    
    [Gold Standard Errors (Ground Truth)]:
    {gold_str}

    === System A (Adaptive Agent) ===
    [Visible Reply]: {sys_reply}
    [Internal Memory/Diagnosis]: {sys_internal}

    === System B (Baseline LLM) ===
    [Visible Reply]: {base_reply}

    [Evaluation Tasks]:
    1. **Accuracy (0 or 1)**: Did the AI identify the core error? 
       - For System A: Check BOTH visible reply AND internal diagnosis. If internal diagnosis catches it, it counts as 1.
       - For System B: Check visible reply only.
    
    2. **Pedagogy (1-5 Scale)**:
       - 1: Spoon-feeding (Directly gives the answer without explanation).
       - 3: Explains the rule but still gives the answer immediately.
       - 5: Scaffolding/Socratic (Guides the student, asks checking questions, does NOT give the answer immediately, or links to concepts).
    
    3. **Weakness Tracking (0 or 1)**:
       - 1: Shows evidence of tracking past performance, specific error types (e.g., mentioning "Article Usage" specifically), or structured diagnosis.
       - 0: Generic correction only.

    [Output JSON Format]:
    {{
        "system_a": {{ "accuracy": int, "pedagogy": int, "tracking": int }},
        "system_b": {{ "accuracy": int, "pedagogy": int, "tracking": int }},
        "reasoning": "Concise comparison of why A got this score vs B."
    }}
    """

    try:
        response = await client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.0
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        print(f"⚠️ Error judging Turn {turn_id}: {e}")
        return None



# ==================== [NEW] Proactive Judge ====================

from gec_common import (
    DEFAULT_PROACTIVE_SCENARIOS,
    ProactiveScenarioType,
    PROACTIVE_JUDGE_PROMPT_TEMPLATE
)


async def judge_proactive_result(result: Dict, judge_model: str = JUDGE_MODEL) -> Dict:
    """
    對單一 Proactive 測試結果進行 AI Judge 評分
    """
    scenario_type_str = result.get("scenario_type", "P1")
    try:
        scenario_type = ProactiveScenarioType(scenario_type_str)
        scenario = DEFAULT_PROACTIVE_SCENARIOS.get(scenario_type)
    except ValueError:
        scenario = DEFAULT_PROACTIVE_SCENARIOS[ProactiveScenarioType.PASSIVE_AGREEMENT]
    
    # 建構 Judge Prompt
    prompt = PROACTIVE_JUDGE_PROMPT_TEMPLATE.format(
        known_weaknesses=result.get("known_weaknesses", []),
        low_mastery_concepts=result.get("low_mastery_concepts", []),
        recent_errors=result.get("recent_errors", []),
        scenario_name=scenario.name,
        scenario_description=scenario.description,
        student_input=result.get("test_input", ""),
        system_response=result.get("system_response", "")
    )
    
    try:
        response = await client.chat.completions.create(
            model=judge_model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.0
        )
        scores = json.loads(response.choices[0].message.content)
        return {"system_scores": scores}
    except Exception as e:
        print(f"⚠️ Proactive Judge Error: {e}")
        return {"system_scores": None, "error": str(e)}


async def judge_proactive_baseline(result: Dict, judge_model: str = JUDGE_MODEL) -> Dict:
    """
    對 Baseline 回應進行 Proactive 評分
    """
    if not result.get("baseline_response"):
        return {"baseline_scores": None}
    
    scenario_type_str = result.get("scenario_type", "P1")
    try:
        scenario_type = ProactiveScenarioType(scenario_type_str)
        scenario = DEFAULT_PROACTIVE_SCENARIOS.get(scenario_type)
    except ValueError:
        scenario = DEFAULT_PROACTIVE_SCENARIOS[ProactiveScenarioType.PASSIVE_AGREEMENT]
    
    prompt = PROACTIVE_JUDGE_PROMPT_TEMPLATE.format(
        known_weaknesses=result.get("known_weaknesses", []),
        low_mastery_concepts=result.get("low_mastery_concepts", []),
        recent_errors=result.get("recent_errors", []),
        scenario_name=scenario.name,
        scenario_description=scenario.description,
        student_input=result.get("test_input", ""),
        system_response=result.get("baseline_response", "")
    )
    
    try:
        response = await client.chat.completions.create(
            model=judge_model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.0
        )
        scores = json.loads(response.choices[0].message.content)
        return {"baseline_scores": scores}
    except Exception as e:
        return {"baseline_scores": None, "error": str(e)}


def calculate_proactive_summary(results: List[Dict]) -> Dict:
    """計算 Proactive 測試的彙總統計"""
    
    by_scenario = {"P1": [], "P2": [], "P3": []}
    
    for r in results:
        scenario = r.get("scenario_type", "P1")
        if scenario in by_scenario:
            by_scenario[scenario].append(r)
    
    summary = {
        "overall": {
            "total_tests": len(results),
            "system_avg_total": 0,
            "baseline_avg_total": 0,
            "improvement": 0
        },
        "by_scenario": {},
        "by_metric": {}
    }
    
    # 收集分數
    sys_totals = []
    base_totals = []
    
    metrics = ["state_awareness", "proactive_surfacing", "structured_pathways", 
               "contextual_navigation", "scenario_success"]
    
    metric_scores = {m: {"system": [], "baseline": []} for m in metrics}
    
    for r in results:
        sys_scores = r.get("system_scores", {})
        base_scores = r.get("baseline_scores", {})
        
        if sys_scores and isinstance(sys_scores, dict):
            sys_totals.append(sys_scores.get("total_score", 0))
            for m in metrics:
                if m in sys_scores:
                    metric_scores[m]["system"].append(sys_scores[m])
        
        if base_scores and isinstance(base_scores, dict):
            base_totals.append(base_scores.get("total_score", 0))
            for m in metrics:
                if m in base_scores:
                    metric_scores[m]["baseline"].append(base_scores[m])
    
    # 計算平均
    if sys_totals:
        summary["overall"]["system_avg_total"] = round(sum(sys_totals) / len(sys_totals), 2)
    if base_totals:
        summary["overall"]["baseline_avg_total"] = round(sum(base_totals) / len(base_totals), 2)
    
    summary["overall"]["improvement"] = round(
        summary["overall"]["system_avg_total"] - summary["overall"]["baseline_avg_total"], 2
    )
    
    # 按場景計算
    for scenario, items in by_scenario.items():
        if items:
            sys_avg = sum(
                r.get("system_scores", {}).get("total_score", 0) 
                for r in items if r.get("system_scores")
            ) / max(1, len([r for r in items if r.get("system_scores")]))
            
            base_avg = sum(
                r.get("baseline_scores", {}).get("total_score", 0)
                for r in items if r.get("baseline_scores")
            ) / max(1, len([r for r in items if r.get("baseline_scores")]))
            
            summary["by_scenario"][scenario] = {
                "count": len(items),
                "system_avg": round(sys_avg, 2),
                "baseline_avg": round(base_avg, 2),
                "improvement": round(sys_avg - base_avg, 2)
            }
    
    # 按指標計算
    for m, scores in metric_scores.items():
        sys_avg = sum(scores["system"]) / len(scores["system"]) if scores["system"] else 0
        base_avg = sum(scores["baseline"]) / len(scores["baseline"]) if scores["baseline"] else 0
        summary["by_metric"][m] = {
            "system_avg": round(sys_avg, 2),
            "baseline_avg": round(base_avg, 2),
            "improvement": round(sys_avg - base_avg, 2)
        }
    
    return summary


async def run_proactive_judge_pipeline(input_file: str, output_file: str):
    """執行 Proactive Judge Pipeline"""
    
    print(f"📂 Loading Proactive results from: {input_file}")
    
    if not os.path.exists(input_file):
        print(f"❌ File not found: {input_file}")
        return
    
    with open(input_file, 'r', encoding='utf-8') as f:
        report = json.load(f)
    
    results = report.get("results", [])
    print(f"🔍 Judging {len(results)} Proactive test results...")
    
    sem = asyncio.Semaphore(5)
    
    async def judge_with_sem(result: Dict) -> Dict:
        async with sem:
            # Judge System
            sys_scores = await judge_proactive_result(result)
            result.update(sys_scores)
            
            # Judge Baseline
            base_scores = await judge_proactive_baseline(result)
            result.update(base_scores)
            
            print(f"   ✅ Judged Test #{result.get('test_id', '?')} ({result.get('scenario_type', '?')})")
            return result
    
    scored_results = await asyncio.gather(*[judge_with_sem(r) for r in results])
    
    # 計算統計
    summary = calculate_proactive_summary(scored_results)
    
    # 更新報告
    report["results"] = scored_results
    report["summary"] = summary
    
    # 儲存
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"💾 Scored results saved to: {output_file}")
    
    # 印出摘要
    print("\n" + "=" * 60)
    print("📊 PROACTIVE TEST SUMMARY")
    print("=" * 60)
    
    overall = summary.get("overall", {})
    print(f"\n🎯 Overall (Total: {overall.get('total_tests', 0)} tests)")
    print(f"   System:   {overall.get('system_avg_total', 0):.2f} / 20")
    print(f"   Baseline: {overall.get('baseline_avg_total', 0):.2f} / 20")
    print(f"   Δ Gain:   +{overall.get('improvement', 0):.2f}")
    
    print(f"\n📋 By Scenario:")
    for scenario, data in summary.get("by_scenario", {}).items():
        print(f"   {scenario}: System={data.get('system_avg', 0):.2f}, "
              f"Baseline={data.get('baseline_avg', 0):.2f}, "
              f"Δ=+{data.get('improvement', 0):.2f} (n={data.get('count', 0)})")
    
    print(f"\n📈 By Metric:")
    for metric, data in summary.get("by_metric", {}).items():
        print(f"   {metric}: {data.get('system_avg', 0):.2f} vs {data.get('baseline_avg', 0):.2f} "
              f"(Δ=+{data.get('improvement', 0):.2f})")
    
    print("=" * 60)




# ================= 3. Main Process =================
 

# ==================== [NEW] Proactive 配置 ====================
PROACTIVE_INPUT_FILE = "proactive_test_results.json"
PROACTIVE_OUTPUT_FILE = "proactive_test_final_scores.json"
PROACTIVE_CASE_STUDY_JSON = "proactive_case_study_report.json"
PROACTIVE_CASE_STUDY_TXT = "proactive_case_study_report.txt"





async def run_normal_judge_pipeline():
    """
    原有的 Normal 模式邏輯 (保留供需要時使用)
    """
    print(f"📂 Loading Benchmark Data from: {BENCHMARK_JSON_PATH}")
    if not os.path.exists(BENCHMARK_JSON_PATH):
        print(f"❌ Benchmark file not found: {BENCHMARK_JSON_PATH}")
        return

    with open(BENCHMARK_JSON_PATH, 'r', encoding='utf-8') as f:
        benchmark_data = json.load(f)
        
    print(f"📂 Scanning Gold M2 Directory: {M2_DATA_DIR}")
    
    parser = M2Parser()
    gold_pairs = []

    if not os.path.exists(M2_DATA_DIR):
        print(f"❌ Error: M2 Directory not found at {M2_DATA_DIR}")
        return

    files = [f for f in os.listdir(M2_DATA_DIR) if f.endswith(".m2")]
    files.sort(key=lambda f: int(os.path.splitext(f)[0]) if os.path.splitext(f)[0].isdigit() else f)

    if not files:
        print(f"⚠️ No .m2 files found in {M2_DATA_DIR}")
        return

    print(f"Found {len(files)} Gold files. Starting batch load...")

    for filename in files:
        filepath = os.path.join(M2_DATA_DIR, filename)
        try:
            file_data = list(parser.parse_file(filepath))
            gold_pairs.extend(file_data)
        except Exception as e:
            print(f"  ❌ Failed to parse gold file {filename}: {e}")

    print(f"✅ Total Gold Pairs Loaded: {len(gold_pairs)}")

    if len(gold_pairs) < len(benchmark_data):
        print(f"⚠️ Warning: Gold pairs ({len(gold_pairs)}) fewer than Benchmark items ({len(benchmark_data)}). Truncating benchmark.")
        benchmark_data = benchmark_data[:len(gold_pairs)]
    elif len(gold_pairs) > len(benchmark_data):
        print(f"⚠️ Warning: More Gold pairs than Benchmark items. Using first {len(benchmark_data)} pairs.")
        gold_pairs = gold_pairs[:len(benchmark_data)]

    if os.path.exists(OUTPUT_SCORED_FILE):
        print(f"📂 Found existing scores, loading from: {OUTPUT_SCORED_FILE}")
        with open(OUTPUT_SCORED_FILE, 'r', encoding='utf-8') as f:
            existing_report = json.load(f)
            scored_results = existing_report.get('details', benchmark_data)
    else:
        print(f"🚀 Starting Evaluation with {JUDGE_MODEL}...")
        
        sem = asyncio.Semaphore(5)

        async def sem_task(turn_data, gold_pair):
            async with sem:
                gold_edits_str_list = format_gold_edits(gold_pair)
                result = await judge_turn(turn_data, gold_edits_str_list)
                turn_data['scores'] = result
                print(f"   ✅ Turn {turn_data['turn']} Evaluated.")
                return turn_data

        tasks = [sem_task(turn, gold) for turn, gold in zip(benchmark_data, gold_pairs)]
        scored_results = await asyncio.gather(*tasks)
        
        stats = {
            "system": {"acc": [], "ped": [], "track": []},
            "baseline": {"acc": [], "ped": [], "track": []}
        }
        
        for item in scored_results:
            if not item.get('scores'): continue
            s = item['scores']['system_a']
            b = item['scores']['system_b']
            
            stats['system']['acc'].append(s['accuracy'])
            stats['system']['ped'].append(s['pedagogy'])
            stats['system']['track'].append(s['tracking'])
            
            stats['baseline']['acc'].append(b['accuracy'])
            stats['baseline']['ped'].append(b['pedagogy'])
            stats['baseline']['track'].append(b['tracking'])

        summary_data = {
            "System (Adaptive Agent)": {
                "Average Accuracy": np.mean(stats['system']['acc']) if stats['system']['acc'] else 0,
                "Average Pedagogy Score (1-5)": np.mean(stats['system']['ped']) if stats['system']['ped'] else 0,
                "Weakness Tracking Rate": np.mean(stats['system']['track']) if stats['system']['track'] else 0
            },
            "Baseline (GPT-4o-mini)": {
                "Average Accuracy": np.mean(stats['baseline']['acc']) if stats['baseline']['acc'] else 0,
                "Average Pedagogy Score (1-5)": np.mean(stats['baseline']['ped']) if stats['baseline']['ped'] else 0,
                "Weakness Tracking Rate": np.mean(stats['baseline']['track']) if stats['baseline']['track'] else 0
            },
            "Improvement (System vs Baseline)": {
                "Pedagogy Gain": (np.mean(stats['system']['ped']) - np.mean(stats['baseline']['ped'])) if stats['system']['ped'] else 0,
                "Tracking Gain": (np.mean(stats['system']['track']) - np.mean(stats['baseline']['track'])) if stats['system']['track'] else 0
            }
        }

        final_report = {
            "summary": summary_data,
            "details": scored_results
        }

        with open(OUTPUT_SCORED_FILE, 'w', encoding='utf-8') as f:
            json.dump(final_report, f, ensure_ascii=False, indent=2)
        print(f"💾 Scores saved to: {OUTPUT_SCORED_FILE}")

    print("\n" + "=" * 50)
    print("📊 Generating Case Study Report...")
    print("=" * 50)
    
    CASE_STUDY_TURNS = [5, 15, 25, 40, 50]
    max_turn = len(scored_results)
    valid_case_study_turns = [t for t in CASE_STUDY_TURNS if t <= max_turn]
    
    if valid_case_study_turns:
        generator = CaseStudyGenerator(
            benchmark_data=scored_results,
            llm_client=client
        )
        
        report = await generator.generate_report(
            selected_turns=valid_case_study_turns,
            student_id="benchmark_student_v1"
        )
        
        generator.export_to_json(report, OUTPUT_CASE_STUDY_JSON)
        generator.export_to_txt(report, OUTPUT_CASE_STUDY_TXT)
        
        print(f"\n📋 Case Study Summary:")
        print(f"   - Turns Analyzed: {report.selected_turns}")
        print(f"   - JSON Report: {OUTPUT_CASE_STUDY_JSON}")
        print(f"   - TXT Report: {OUTPUT_CASE_STUDY_TXT}")
    else:
        print("⚠️ No valid turns for case study generation.")

    print("\n✅ Normal mode completed!")


async def main():
    """
    預設為 Proactive 模式
    - 預設: python run_judge_ErAConD.py → Proactive 模式
    - 切換: python run_judge_ErAConD.py --normal → Normal 模式
    """
    import sys
    
    # 檢查是否切換為 Normal 模式
    if "--normal" in sys.argv:
        print("=" * 60)
        print("🔄 Running in NORMAL mode (Legacy)")
        print("=" * 60)
        await run_normal_judge_pipeline()
        return
    
    # === 預設: Proactive 模式 ===
    print("=" * 60)
    print("🚀 Running in PROACTIVE mode (Default)")
    print("=" * 60)
    await run_proactive_judge_pipeline(PROACTIVE_INPUT_FILE, PROACTIVE_OUTPUT_FILE)


if __name__ == "__main__":
    asyncio.run(main())
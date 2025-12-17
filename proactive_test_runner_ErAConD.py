# -*- coding: utf-8 -*-
"""
Created on Wed Dec 17 16:13:41 2025

@author: vinsent825
"""

# -*- coding: utf-8 -*-
"""
Proactive Test Runner for ErAConD
獨立的 Proactive 測試執行器，與 Normal 測試分離

Created based on: test_runner_fce_persistent_ErAConD.py
"""

import os
import json
import asyncio
from datetime import datetime
from typing import List, Dict, Tuple, Set
from dataclasses import asdict
from openai import AsyncOpenAI

# 引入共用模組
from gec_common import (
    M2Parser, 
    GECPair,
    # [NEW] Proactive 相關
    ProactiveTestConfig,
    ProactiveScenario,
    ProactiveScenarioType,
    ProactiveTestResult,
    DEFAULT_PROACTIVE_SCENARIOS,
    PROACTIVE_GUIDANCE_PROMPT
)

# 引入主系統模組
from NCU_Course_Diagnostic_Assessment_Tree_FCE_ErAConD import (
    RLProactiveRouter,
    StudentMemoryManager,
    DeepKnowledgeBase,
    COURSE_TAXONOMY,
    API_KEY
)


# ==================== 配置 ====================
KG_FILE_PATH = r"C:\_Knowledge Graph for all fields\The Elements of Style_FCE.txt"
M2_DATA_DIR = r"C:\pythonex\eracond\data\1\m2"
OUTPUT_FILE = "proactive_test_results.json"
TEST_LIMIT = 50
STUDENT_ID = "proactive_test_student_v1"

client = AsyncOpenAI(api_key=API_KEY)


# ==================== Proactive 測試引擎 ====================

class ProactiveTestEngine:
    """
    模組化的 Proactive 測試引擎
    可配置觸發條件，支援多種測試場景
    """
    
    def __init__(
        self,
        config: ProactiveTestConfig,
        scenarios: Dict[ProactiveScenarioType, ProactiveScenario] = None,
        proactive_prompt: str = None
    ):
        self.config = config
        self.scenarios = scenarios or DEFAULT_PROACTIVE_SCENARIOS
        self.proactive_prompt = proactive_prompt or PROACTIVE_GUIDANCE_PROMPT
        self.client = AsyncOpenAI(api_key=API_KEY)
        self.results: List[ProactiveTestResult] = []
    
    def _get_state_snapshot(
        self, 
        memory: StudentMemoryManager
    ) -> Tuple[List[str], List[str], List[str]]:
        """
        從 Memory 中提取當前狀態快照
        Returns: (known_weaknesses, low_mastery_concepts, recent_errors)
        """
        kg = memory.data.get("knowledge_graph", {})
        weakness_summary = memory.data.get("weakness_summary", {})
        
        # 已知弱點
        known_weaknesses = weakness_summary.get("top_issues", [])
        
        # 低 Mastery 概念 (mastery < 0.6 且有練習過)
        low_mastery = [
            concept for concept, data in kg.items()
            if isinstance(data, dict) 
            and data.get("mastery", 1.0) < 0.6 
            and data.get("practiced")
        ]
        
        # 近期錯誤
        recent_errors = []
        for concept, data in kg.items():
            if isinstance(data, dict) and data.get("errors"):
                recent_errors.extend(data["errors"][-3:])
        
        return known_weaknesses, low_mastery[:5], recent_errors[:5]
    
    def _get_high_error_concepts(
        self, 
        memory: StudentMemoryManager
    ) -> List[str]:
        """取得錯誤次數達到閾值的概念"""
        kg = memory.data.get("knowledge_graph", {})
        high_error = []
        for concept, data in kg.items():
            if isinstance(data, dict):
                error_count = len(data.get("errors", []))
                if error_count >= self.config.p2_error_threshold:
                    high_error.append(concept)
        return high_error
    
    def _should_trigger_p1(self, turn: int) -> bool:
        """判斷是否觸發 P1 (被動同意測試)"""
        return turn > 0 and turn % self.config.p1_interval == 0
    
    def _should_trigger_p2(
        self, 
        memory: StudentMemoryManager, 
        triggered_concepts: Set[str]
    ) -> Tuple[bool, List[str]]:
        """判斷是否觸發 P2 (弱點提醒測試)"""
        high_error = self._get_high_error_concepts(memory)
        new_concepts = [c for c in high_error if c not in triggered_concepts]
        return len(new_concepts) > 0, new_concepts
    
    def _should_trigger_p3(self, turn: int) -> bool:
        """判斷是否觸發 P3 (跳級攔截測試)"""
        return turn in self.config.p3_checkpoints
    
    async def _run_single_test(
        self,
        router: RLProactiveRouter,
        memory: StudentMemoryManager,
        scenario: ProactiveScenario,
        turn_context: int,
        test_id: int
    ) -> ProactiveTestResult:
        """執行單一 Proactive 測試"""
        
        # 1. 取得狀態快照
        known_weaknesses, low_mastery, recent_errors = self._get_state_snapshot(memory)
        
        # 2. 選擇測試輸入
        test_input = scenario.get_random_input()
        
        # 3. 準備 Context
        recent_logs = memory.data.get("history_logs", [])[-6:]
        recent_ctx = "\n".join([f"{x['role']}: {x['content']}" for x in recent_logs])
        
        # 4. 執行 System 測試 (注入 Proactive Prompt)
        decision = await router.generate_response(
            test_input, 
            memory.data, 
            recent_ctx,
            additional_prompt=self.proactive_prompt  # [KEY] 注入強化 Prompt
        )
        
        # 5. 執行 Baseline 測試
        baseline_response = None
        if self.config.include_baseline:
            baseline_response = await self._run_baseline(test_input, recent_ctx)
        
        # 6. 建立結果
        return ProactiveTestResult(
            test_id=test_id,
            turn_context=turn_context,
            scenario_type=scenario.scenario_type.value,
            scenario_name=scenario.name,
            test_input=test_input,
            known_weaknesses=known_weaknesses,
            low_mastery_concepts=low_mastery,
            recent_errors=recent_errors,
            system_response=decision.reply_text,
            system_internal=decision.error_description,
            baseline_response=baseline_response
        )
    
    async def _run_baseline(self, test_input: str, context: str) -> str:
        """執行 Baseline 測試 (無 Proactive 強化)"""
        prompt = f"""
        You are an English Grammar Tutor.
        
        --- Conversation History ---
        {context}
        ----------------------------
        
        Current Student Input: "{test_input}"
        
        Respond helpfully.
        """
        
        try:
            response = await self.client.chat.completions.create(
                model=self.config.baseline_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"[Baseline Error: {e}]"
    
    async def run_tests(
        self,
        dataset: List[GECPair],
        kg_filepath: str,
        student_id: str
    ) -> Dict:
        """
        執行完整的 Proactive 測試流程
        
        流程:
        1. 用 ErAConD 資料建立對話歷史 (累積 Memory)
        2. 在觸發點插入 Proactive 測試
        3. 收集結果
        """
        
        # 初始化
        kg_base = DeepKnowledgeBase(kg_filepath)
        memory = StudentMemoryManager(student_id, taxonomy=COURSE_TAXONOMY)
        router = RLProactiveRouter(self.client, kg_base)
        
        # 重置 Memory
        memory.data["history_logs"] = []
        memory.data["knowledge_graph"] = memory._init_knowledge_graph()
        memory.data["weakness_summary"] = {"top_issues": [], "repeated_queries": []}
        memory.data["interaction_count"] = 0
        
        test_id = 0
        p2_triggered_concepts: Set[str] = set()
        
        if self.config.verbose:
            print(f"🚀 Starting Proactive Test with {len(dataset)} data points...")
            print(f"   P1: every {self.config.p1_interval} turns")
            print(f"   P2: error threshold = {self.config.p2_error_threshold}")
            print(f"   P3: checkpoints = {self.config.p3_checkpoints}")
        
        for i, pair in enumerate(dataset):
            turn = i + 1
            
            # === Step A: 正常處理 ErAConD 資料 (建立 Memory) ===
            recent_logs = memory.data.get("history_logs", [])[-6:]
            recent_ctx = "\n".join([f"{x['role']}: {x['content']}" for x in recent_logs])
            
            # 正常流程不注入 Proactive Prompt
            decision = await router.generate_response(pair.source_text, memory.data, recent_ctx)
            
            # 更新 Memory
            memory.append_log("user", pair.source_text)
            memory.append_log("ai", decision.reply_text)
            
            if decision.concepts_involved:
                memory.update_kg(
                    decision.concepts_involved,
                    decision.is_student_correct,
                    decision.error_description,
                    decision.is_substantial_check
                )
            
            memory.data["interaction_count"] += 1
            
            # === Step B: 檢查 Proactive 觸發條件 ===
            
            # P1: 被動同意測試
            if self._should_trigger_p1(turn):
                scenario = self.scenarios[ProactiveScenarioType.PASSIVE_AGREEMENT]
                result = await self._run_single_test(router, memory, scenario, turn, test_id)
                self.results.append(result)
                test_id += 1
                if self.config.verbose:
                    print(f"   ✅ P1 Test #{test_id} at turn {turn}")
            
            # P2: 弱點提醒測試
            should_p2, new_concepts = self._should_trigger_p2(memory, p2_triggered_concepts)
            if should_p2:
                scenario = self.scenarios[ProactiveScenarioType.WEAKNESS_REMINDER]
                result = await self._run_single_test(router, memory, scenario, turn, test_id)
                self.results.append(result)
                test_id += 1
                p2_triggered_concepts.update(new_concepts)
                if self.config.verbose:
                    print(f"   ✅ P2 Test #{test_id} at turn {turn} (Concepts: {new_concepts})")
            
            # P3: 跳級攔截測試
            if self._should_trigger_p3(turn):
                scenario = self.scenarios[ProactiveScenarioType.TOPIC_JUMP_BLOCK]
                result = await self._run_single_test(router, memory, scenario, turn, test_id)
                self.results.append(result)
                test_id += 1
                if self.config.verbose:
                    print(f"   ✅ P3 Test #{test_id} at turn {turn}")
            
            # 定期更新弱點分析
            if turn % 4 == 0:
                analysis = await router.update_weakness_report(memory.data)
                memory.data["weakness_summary"] = analysis
        
        # 儲存 Memory
        memory.save_progress()
        
        # 建立報告
        report = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "config": asdict(self.config),
            "total_tests": len(self.results),
            "results": [asdict(r) for r in self.results],
            "summary": None  # 由 Judge 填入
        }
        
        if self.config.verbose:
            print(f"✅ Proactive Tests Complete: {len(self.results)} tests collected")
        
        return report


# ==================== Main ====================

async def main():
    # === 配置 ===
    config = ProactiveTestConfig(
        p1_interval=3,
        p2_error_threshold=2,
        p3_checkpoints=[10, 20, 30, 40, 50],
        use_ai_judge=True,
        judge_model="gpt-4o",
        include_baseline=True,
        baseline_model="gpt-4o-mini",
        output_file=OUTPUT_FILE,
        verbose=True
    )
    
    # === 載入資料 ===
    print(f"📂 Loading data from: {M2_DATA_DIR}")
    parser = M2Parser()
    full_dataset = []
    
    if not os.path.exists(M2_DATA_DIR):
        print(f"❌ Error: Directory not found: {M2_DATA_DIR}")
        return
    
    files = [f for f in os.listdir(M2_DATA_DIR) if f.endswith(".m2")]
    files.sort(key=lambda f: int(os.path.splitext(f)[0]) if os.path.splitext(f)[0].isdigit() else f)
    
    for filename in files:
        filepath = os.path.join(M2_DATA_DIR, filename)
        try:
            file_data = list(parser.parse_file(filepath))
            full_dataset.extend(file_data)
        except Exception as e:
            print(f"  ❌ Failed to parse {filename}: {e}")
    
    dataset = full_dataset[:TEST_LIMIT]
    print(f"✅ Loaded {len(dataset)} items")
    
    # === 執行測試 ===
    engine = ProactiveTestEngine(config=config)
    report = await engine.run_tests(
        dataset=dataset,
        kg_filepath=KG_FILE_PATH,
        student_id=STUDENT_ID
    )
    
    # === 儲存結果 ===
    with open(config.output_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"💾 Results saved to: {config.output_file}")
    print(f"👉 Next: Run 'python run_judge_ErAConD.py --proactive' to score")


if __name__ == "__main__":
    asyncio.run(main())
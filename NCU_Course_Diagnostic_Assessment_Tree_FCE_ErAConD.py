# -*- coding: utf-8 -*-
"""
Created on Wed Dec 17 11:36:44 2025

@author: vinsent825
"""
 

 
 

import os
import asyncio
import json
from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass

# 第三方套件
from openai import AsyncOpenAI
import nest_asyncio
nest_asyncio.apply()

# ==================== 配置區域 ====================
# API_KEY = os.environ.get("OPENAI_API_KEY")
API_KEY = os.environ.get("OPENAI_API_KEY", "")

STORAGE_DIR = r"c:\pythonex"
# KG_FILE_PATH = r"C:\_Knowledge Graph for all fields\AILecture5RL.txt"
# KG_FILE_PATH = r"C:\_NCU\114582007\^博士班 NCU 114第一學期\_人工智慧\期末_Adaptive Course Tutoring Agent based on Knowledge Graph and Proactive Fluency Tracking\fce\m2\fce.dev.gold.bea19.m2"
KG_FILE_PATH = r"C:\_Knowledge Graph for all fields\The Elements of Style_FCE.txt"

if not os.path.exists(STORAGE_DIR):
    try: os.makedirs(STORAGE_DIR)
    except: STORAGE_DIR = "."

DEBUG_MODE = True

# ==================== 模組 0: 課程地圖 ====================
# 這是 GPT 的導航地圖，與 Knowledge Graph 的 key 對應
COURSE_TAXONOMY = {
  "assessment_tree_taxonomy_MECE_v4.1": {
    "metadata": {
      "version": "4.1",
      "description": "Enhanced MECE taxonomy for English grammar error correction, refined with insights from learner error corpus. Emphasizes a diagnostic, learner-centric pathway from components to discourse, with special attention to multi-layered and ambiguous errors.",
      "last_updated": "2025-12-14",
      "coverage": "Morphological, syntactic, lexical, orthographic, and discourse-level errors; organized as a hierarchical learning and diagnostic roadmap.",
      "refinement_basis": "Analysis of annotated learner corpus reveals need for finer subcategories and clearer diagnostic pointers."
    },
    "1.0_Grammar_Components": {
      "description": "Foundation: Core grammatical elements (WHAT is wrong). Start here to build understanding of individual parts of speech and their rules before tackling relations.",
      "learning_focus": "Master basic rules and common error patterns for each component through targeted exercises.",
      "diagnostic_note": "Errors here are often 'local' but can cascade. Check adjacent components (e.g., a verb error may affect tense, agreement, and form)."
    },
    "1.1_Noun_System": {
      "1.1.1_Articles": {
        "description": "Definiteness, indefinite/specific usage, zero article",
        "learning_focus": "Practice omission, insertion, and wrong choice in countable/uncountable contexts.",
        "corpus_insight": "Common in generic statements ('*the* mankind') and with abstract nouns."
      },
      "1.1.2_Noun_Number": {
        "description": "Singular/plural forms, agreement, irregulars, mass nouns",
        "learning_focus": "Drill regular/irregular plurals, subject-verb agreement with quantifiers, and uncountable nouns.",
        "corpus_insight": "Errors with irregulars ('mans', 'wemon'), and quantifier agreement ('hundred of people goes')."
      },
      "1.1.3_Noun_Countability": {
        "description": "Count vs. non-count distinctions and quantifiers",
        "learning_focus": "Exercises on treating uncountables as countables and mismatched quantifiers (much/many, few/a few)."
      },
      "1.1.4_Possessive_Forms": {
        "description": "Apostrophe usage for possession vs. descriptive phrases",
        "learning_focus": "Differentiate necessary vs. unnecessary possessives (e.g., 'kitchen window' vs. 'kitchen's window').",
        "corpus_insight": "Learners often overuse possessive or use incorrect structure ('the house of Pat' vs. 'Pat's house')."
      }
    },
    "1.2_Verb_System": {
      "1.2.1_Tense": {
        "description": "Time reference: simple, perfect, past vs. present perfect, sequence of tenses",
        "learning_focus": "Timeline exercises for tense selection and form errors; backshifting in reported speech.",
        "corpus_insight": "Common in narrative shifts ('I told her that my parents *are* going to divorce') and conditionals."
      },
      "1.2.2_Aspect": {
        "description": "Progressive (ongoing) and perfect (completed) aspects",
        "learning_focus": "Contrast temporary states vs. permanent, and completion markers.",
        "corpus_insight": "Confusion between simple past and past progressive for background actions ('I went to my room and I *was crying*')."
      },
      "1.2.3_Voice": {
        "description": "Active vs. passive construction and form",
        "learning_focus": "When to use passive for focus shift; correct by-phrase and form errors.",
        "corpus_insight": "Learners may create awkward passives ('where are *showed* latest fashions')."
      },
      "1.2.4_Modality": {
        "description": "Modal verbs for possibility, obligation, ability; sequence of modals",
        "learning_focus": "Meaning distinctions (can/could, will/would) and perfect modals.",
        "corpus_insight": "Errors in hypotheticals ('if the rain *would have come*') and polite requests ('*Could* it be possible?' vs. '*Would* it be possible?')."
      },
      "1.2.5_Subject_Verb_Agreement": {
        "description": "Number/person agreement, collective nouns, quantifiers, intervening phrases",
        "learning_focus": "Complex subjects (e.g., 'none of', 'a number of') and intervening phrases.",
        "corpus_insight": "Agreement with quantifiers ('hundreds of people *goes*') is a persistent challenge."
      },
      "1.2.6_Verb_Forms": {
        "description": "Infinitive/gerund/participle choice after verbs/prepositions; base form errors",
        "learning_focus": "Verb pattern drills (enjoy doing, suggest going, make someone do).",
        "corpus_insight": "High-frequency errors after perception/causative verbs ('heard my mother *to tell*', 'made me *to laugh*')."
      }
    },
    "1.3_Modifier_System": {
      "1.3.1_Adjectives": {
        "description": "Form, order, vs. adverbs; Attributive vs. Predicative use",
        "learning_focus": "Adjective sequencing (opinion-size-age) and adverb modification."
      },
      "1.3.2_Adverbs": {
        "description": "Form (-ly), placement (mid-position, front, end); Formational Irregularities",
        "learning_focus": "Frequency/degree adverb position and intensity modifiers.",
        "corpus_insight": "Misformation ('*actualy*', '*extremly*') and misplacement are common."
      },
      "1.3.3_Comparison_Structures": {
        "description": "Comparatives, superlatives, as...as, than",
        "learning_focus": "Irregular forms, double comparatives, parallel comparisons."
      }
    },
    "1.4_Pronoun_System": {
      "1.4.1_Personal_Pronouns": {
        "description": "Case (subject/object), number, reflexives, consistency",
        "learning_focus": "Object vs. subject pronouns in compounds (you and me), maintaining pronoun person/number agreement.",
        "corpus_insight": "Shifts in point of view ('technology... on *your* own mind') and case errors ('my parents and *me*')."
      },
      "1.4.2_Relative_Pronouns": {
        "description": "Who/which/that/whose; restrictive vs. non-restrictive; omission",
        "learning_focus": "Omission in defining clauses and preposition placement."
      },
      "1.4.3_Demonstratives": {
        "description": "This/that/these/those agreement and reference",
        "learning_focus": "Proximity and number matching."
      },
      "1.4.4_Dummy_Subjects": {
        "description": "Extraposition with it/there",
        "learning_focus": "Impersonal structures (It is important..., There are...)."
      }
    },
    "1.5_Connection_System": {
      "1.5.1_Prepositions": {
        "description": "Time/place/movement; dependent prepositions; phrasal verb particles",
        "learning_focus": "Idiomatic usage (interested in, depend on) and omission/insertion.",
        "corpus_insight": "One of the most frequent error types. Includes wrong prep ('angry *with* this situation'), missing prep ('married *with* them'), and redundant prep ('discuss *about*')."
      },
      "1.5.2_Conjunctions": {
        "description": "Coordinating (and/but/or) vs. subordinating (because/although); Correlative Conjunctions (not only... but also)",
        "learning_focus": "Avoiding comma splices and run-ons; Mastering correlative pair agreement and punctuation."
      },
      "1.5.3_Complementizers": {
        "description": "That vs. zero complementizer, infinitive vs. gerund complements",
        "learning_focus": "Verb-specific patterns (want to, enjoy doing, suggest that)."
      }
    },
    "2.0_Grammar_Relations": {
      "description": "Intermediate: Structural arrangement (HOW elements combine). Build on 1.0 to understand sentence-level organization.",
      "learning_focus": "Sentence-building exercises focusing on order, naturalness, and complexity.",
      "diagnostic_note": "Errors here often require looking at multiple words and their relationships. Check for consistency and parallelism."
    },
    "2.1_Word_Order": {
      "2.1.1_Basic_SVO_&_Inversion": {
        "learning_focus": "Question/inversion forms, object placement, adverb positioning."
      },
      "2.1.2_Adverbial_Placement": {
        "learning_focus": "Avoiding ambiguity with frequency/manner adverbs; mid-position adverbs with auxiliaries."
      },
      "2.1.3_Multiple_Modifiers_Order": {
        "learning_focus": "Standard adjective order drills; ordering of adverbial phrases."
      }
    },
    "2.2_Collocation_and_Idiomaticity": {
      "2.2.1_Verb_Noun_Collocations": {
        "learning_focus": "Common pairs (make a decision, take a risk, do homework).",
        "corpus_insight": "Verb choice errors ('*make* a party' vs. '*have* a party')."
      },
      "2.2.2_Adjective_Noun_Collocations": {
        "learning_focus": "Natural combinations (heavy rain, strong coffee)."
      },
      "2.2.3_Prepositional_Phrases_&_Fixed_Expressions": {
        "learning_focus": "Fixed expressions (on behalf of, in spite of, *in* my opinion)."
      },
      "2.2.4_Phrasal_Verbs": {
        "learning_focus": "Particle meaning and separability."
      }
    },
    "2.3_Sentence_Structure": {
      "2.3.1_Sentence_Types_&_Boundaries": {
        "learning_focus": "Fragment/run-on/comma splice correction and complex sentence building.",
        "corpus_insight": "Frequent run-ons and comma splices in informal narrative writing."
      },
      "2.3.2_Parallelism": {
        "learning_focus": "List Symmetry and Grammatical Form Consistency in comparisons, series, and correlative structures."
      },
      "2.3.3_Subordination_&_Embedding": {
        "learning_focus": "Logical dependency with subordinators; correct embedding of clauses.",
        "corpus_insight": "Errors in reported speech and relative clause attachment."
      },
      "2.3.4_Modifier_Placement_&_Attachment": {
        "description": "Dangling and Misplaced Modifiers leading to ambiguity",
        "learning_focus": "Practice placing modifiers adjacent to the word they modify.",
        "corpus_insight": "Includes issues like '*affected with this situation* told Nick...'"
      }
    },
    "3.0_Lexical_Choice_&_Form": {
      "description": "Advanced vocabulary precision and word formation. Integrate with prior sections for natural expression.",
      "learning_focus": "Vocabulary expansion, nuance exercises, and morphological awareness.",
      "diagnostic_note": "Errors may masquerade as grammar problems. Check if the intended word is correct, or if it's a formed incorrectly."
    },
    "3.1_Word_Choice_Errors": {
      "3.1.1_Semantic_Errors_&_Confusables": {
        "description": "Confusing near synonyms, homophones (affect/effect, lay/lie), and false friends.",
        "corpus_insight": "'*spect*' for 'expect', '*thing*' for 'think', '*good*' for 'well/okay'."
      },
      "3.1.2_Register_Mismatch": {
        "description": "Inappropriate formality or tone (e.g., using slang in formal writing)."
      },
      "3.1.3_Precision_&_Specificity": {
        "description": "Vagueness; Overuse of general nouns/verbs ('thing', 'get', 'do'); L1-influenced calques.",
        "corpus_insight": "Use of '*the mankind*', '*sourvive*' (for 'survive'), '*make business*'."
      }
    },
    "3.2_Word_Formation": {
      "3.2.1_Derivational_Morphology": {
        "description": "Incorrect suffix/prefix choice or spelling ('carefuly', 'enjouable', 'accomodation').",
        "corpus_insight": "High-frequency spelling-based errors related to suffix rules."
      },
      "3.2.2_Inflectional_Morphology": {
        "description": "Incorrect application of inflectional rules for tense, number, comparison ('goed', 'baddest')."
      },
      "3.2.3_Compounding_&_Spacing": {
        "description": "Incorrect formation of open, hyphenated, or closed compounds ('swimingpool', 'everyday' as adj.)."
      }
    },
    "3.3_Redundancy_and_Economy": {
      "learning_focus": "Conciseness editing practice; removing pleonasms and empty phrases."
    },
    "4.0_Orthography_&_Mechanics": {
      "description": "Surface conventions. Practice proofreading after composing sentences.",
      "learning_focus": "Polishing exercises; often combined with all prior levels.",
      "diagnostic_note": "Spelling errors can be phonological, morphological, or typographic. Punctuation errors are often structural."
    },
    "4.1_Spelling": {
      "4.1.1_Phonological": {"description": "Sound-to-spelling mismatches ('diferent', 'begining')."},
      "4.1.2_Morphological": {"description": "Errors in adding suffixes ('written', 'fascinated')."},
      "4.1.3_Typographic_&_Common_Confusions": {"description": "'their/there', 'your/you're', single/double letters ('oportunity')."}
    },
    "4.2_Punctuation": {
      "4.2.1_Sentence_Boundaries": {"description": "Comma splices, run-ons, fragments."},
      "4.2.2_Clausal_Punctuation": {"description": "Commas with subordinators, non-restrictive clauses, series."},
      "4.2.3_Other_Punctuation": {"description": "Apostrophes, quotation marks, hyphens, capitalization within titles."}
    },
    "4.3_Capitalization": {},
    "4.4_Typography_&_Formatting": {"description": "Issues like 'I'am', spacing after punctuation."},
    "5.0_Discourse_and_Coherence": {
      "description": "Text-level mastery. Apply to paragraphs and essays after sentence proficiency.",
      "learning_focus": "Cohesive writing tasks and coherence editing.",
      "diagnostic_note": "Problems here stem from poor planning or L1 discourse patterns. Look for thematic development and logical connectors."
    },
    "5.1_Cohesion": {
      "description": "Use of pronouns, conjunctions, lexical repetition, and substitution to create links.",
      "corpus_insight": "Pronoun reference errors ('it' referring to a vague idea) and overuse of 'and' for connection."
    },
    "5.2_Coherence_&_Genre_Conventions": {
      "description": "Overall logical flow, paragraph structure, adherence to letter/essay/narrative format.",
      "corpus_insight": "Informal structures in formal letters, lack of clear paragraphing."
    },
    "6.0_Special_Categories_&_Diagnostic_Tools": {
      "description": "Diagnostic tools and edge cases for complex, multi-layered, or ambiguous errors. Use throughout for analytical skill development.",
      "learning_focus": "Develop analytical skills for ambiguous or multi-layered issues.",
      "subcategories": {
        "6.1_Multi-layered_Errors": {
          "description": "A single word or phrase violates multiple rules simultaneously (e.g., '*would have came*' involves tense, aspect, and irregular form).",
          "action": "Deconstruct into component errors for targeted correction."
        },
        "6.2_Ambiguous_Or_Unclear_Intention": {
          "description": "The error is clear, but the intended meaning is opaque, making correction guesswork (marked as UNK in corpus).",
          "action": "Focus on making the sentence grammatical and clear, proposing the most likely correction based on context."
        },
        "6.3_Idiomatic_Overhaul_Required": {
          "description": "The sentence is so unnatural that a phrase-level or full-clause rewrite is better than a word-for-word correction (e.g., 'where are showed latest fashions').",
          "action": "Practice paraphrasing and restructuring sentences for naturalness."
        },
        "6.4_L1_Interference_Indicators": {
          "description": "Errors that strongly suggest direct translation from the learner's first language (e.g., preposition choice, article omission, word order).",
          "action": "Contrastive analysis exercises focusing on L1-L2 differences in specific structures."
        }
      }
    }
  },
  "learning_&_diagnostic_pathway": {
    "progression": [
      "Diagnose: Use 6.0 to identify complex error types and determine if the issue is component-based, relational, or lexical.",
      "Foundation: Start with 1.0 Grammar Components: Address core element errors first, as they block higher-level accuracy.",
      "Structure: Move to 2.0 Grammar Relations: Fix sentence-level syntax, word order, and collocation issues.",
      "Refinement: Advance to 3.0 Lexical Choice: Refine word precision, register, and morphological accuracy.",
      "Polish: Focus on 4.0 Orthography: Proofread for spelling, punctuation, and mechanics.",
      "Mastery: Integrate 5.0 Discourse: Ensure paragraph and text coherence, appropriate for genre.",
      "Cycle: Use 6.0 throughout: Continuously analyze tricky errors to deepen understanding."
    ],
    "practice_strategy": "Isolated Drills (1.0) → Sentence Assembly/Correction (2.0) → Paraphrasing & Rewriting (3.0, 6.3) → Proofreading Exercises (4.0) → Guided Composition (5.0) → Diagnostic Error Analysis (6.0)."
  }
    
  
}

# ==================== 模組 1: 知識庫與工具 ====================
def get_timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

import logging

class DeepKnowledgeBase:
    """
    A robust Knowledge Base manager that handles text loading with multiple encoding fallbacks.
    """
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.logger = logging.getLogger(__name__)
        self.content = self._load_content()

    def _load_content(self) -> str:
        if not os.path.exists(self.filepath):
            # 容錯處理：不 Crash，僅記錄並回傳空字串
            print(f"⚠️ Knowledge Base file not found: {self.filepath}. Initializing empty KB.")
            return ""

        # Robustness: 嘗試多種常見編碼
        encodings_to_try = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252', 'big5']
        
        for encoding in encodings_to_try:
            try:
                with open(self.filepath, 'r', encoding=encoding) as f:
                    text = f.read()
                    print(f"✅ KB Loaded successfully with encoding: {encoding}")
                    
                    # Limit length to prevent context overflow
                    max_len = 60000
                    if len(text) > max_len:
                        return text[:max_len] + "\n... [Content truncated] ..."
                    return text
            except UnicodeDecodeError:
                continue # Try next encoding
            except Exception as e:
                print(f"❌ Error reading KB with {encoding}: {e}")
                
        print(f"❌ Failed to load KB file {self.filepath} with any supported encoding.")
        return ""

    def has_content(self) -> bool:
        return len(self.content) > 0

# ==================== 模組 2: 知識圖譜記憶管理器 (核心升級) ====================

class StudentMemoryManager:
    """
    Generic Memory Manager.
    Does NOT know about 'English Grammar'. It only knows about 'Concepts' provided in taxonomy.
    """
    def __init__(self, student_id: str, taxonomy: Dict, storage_dir: str = STORAGE_DIR):
        self.student_id = student_id
        self.storage_dir = storage_dir
        self.taxonomy = taxonomy  # 注入課程結構
        
        if not os.path.exists(self.storage_dir):
            os.makedirs(self.storage_dir, exist_ok=True)
            
        self.filepath = os.path.join(storage_dir, f"{student_id}.json")
        self.data = self._load_or_create()

    def _init_knowledge_graph(self) -> Dict:
        """
        Dynamically builds the tracking graph based on the injected Taxonomy.
        This makes the class reusable for ANY subject (Math, Physics, Coding).
        """
        kg_structure = {}
        
        # 遞迴或迭代解析 Taxonomy 字典，找出所有的 "葉節點" (具體概念)
        # 假設 Taxonomy 結構是 Section -> SubSection -> Concept
        # 我們撰寫一個通用的解析器
        
        def extract_concepts(node, parent_key=""):
            for key, value in node.items():
                if key == "metadata" or key == "learning_&_diagnostic_pathway":
                    continue
                
                # 判斷是否為「概念節點」(通常包含 description 或 learning_focus)
                if isinstance(value, dict):
                    if "description" in value or "learning_focus" in value:
                        # 這是一個可學習的概念
                        kg_structure[key] = {
                            "mastery": 0.0,
                            "errors": [],
                            "prereqs": [], # 未來可從 metadata 解析
                            "practiced": None,
                            "category": parent_key
                        }
                    
                    # 繼續往下找 (處理巢狀結構)
                    extract_concepts(value, parent_key=key)

        extract_concepts(self.taxonomy)
        return kg_structure

    def _load_or_create(self) -> Dict:
        # 標準結構 (泛用化)
        default_data = {
            "student_id": self.student_id,
            "created_at": get_timestamp(),
            "last_topic": "General", # 泛用預設值
            "proficiency_level": "Beginner",
            "summary": "New Student",
            "interaction_count": 0,
            "weakness_summary": {"top_issues": [], "repeated_queries": []},
            "remediation_plan": [],
            # 動態生成 KG
            "knowledge_graph": self._init_knowledge_graph(), 
            "history_logs": []
        }

        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, 'r', encoding='utf-8') as f:
                    saved = json.load(f)
                    
                    # Merge Logic (Robustness):
                    # 確保新加入 Taxonomy 的概念會被合併進舊存檔
                    if "knowledge_graph" in saved:
                        current_kg_keys = default_data["knowledge_graph"].keys()
                        for key in current_kg_keys:
                            if key not in saved["knowledge_graph"]:
                                saved["knowledge_graph"][key] = default_data["knowledge_graph"][key]
                    
                    return saved
            except Exception as e:
                print(f"⚠️ Error loading memory file: {e}. Creating new.")
        
        return default_data
    
    

    def update_kg(self, concepts: List[str], is_correct: bool, error_msg: str, is_substantial: bool):
        kg = self.data["knowledge_graph"]
        ts = get_timestamp()
        
        for c in concepts:
            if c in kg:
                node = kg[c]
                
                # 1. 【絕對保留】無論回答品質如何，都更新「最後練習時間」
                # 這樣系統才知道這個概念最近剛被提到過
                node["practiced"] = ts
                
                # 2. 分數更新邏輯 (加入防守機制)
                if is_correct:
                    if is_substantial:
                        # 只有在「實質驗證」且「回答正確」時，才加分
                        node["mastery"] = min(1.0, node["mastery"] + 0.15)
                    else:
                        # 如果學生只是說 "OK" (非實質驗證)，不加分，也不扣分
                        # 可以在這裡 print 一個 debug 訊息
                        if DEBUG_MODE: print(f"Concept [{c}] visited but not scored (Passive agreement).")
                        pass 
                else:
                    # 回答錯誤：無論是否實質，答錯通常代表觀念不清，予以扣分
                    node["mastery"] = max(0.0, node["mastery"] - 0.1)
                    if error_msg and error_msg not in node["errors"]:
                        node["errors"].append(error_msg)
                        
                        

    def append_log(self, role: str, content: str):
        self.data["history_logs"].append({
            "timestamp": get_timestamp(),
            "role": role,
            "content": content
        })

    def save_progress(self):
        try:
            with open(self.filepath, 'w', encoding='utf-8') as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"❌ Error saving memory: {e}")

    def get_weak_concepts(self) -> List[str]:
        kg = self.data["knowledge_graph"]
        return [k for k, v in kg.items() if v["mastery"] < 0.6 and v["practiced"] is not None]
    
    
    
# ==================== 模組 3: 路由器 (Proactive Logic) ====================
@dataclass
class TutorResponse:
    reply_text: str
    current_topic: str
    detected_level: str
    should_exit: bool
    concepts_involved: List[str] # 這次對話涉及哪些 KG 節點    
    is_student_correct: bool     # 學生回答是否正確
    error_description: str       # 錯誤描述
    is_substantial_check: bool = False

class RLProactiveRouter:
    def __init__(self, client: AsyncOpenAI, kg_base: DeepKnowledgeBase):
        self.client = client
        self.kg_base = kg_base
        self.course_map_str = json.dumps(COURSE_TAXONOMY, ensure_ascii=False)

    async def generate_response(self, user_input: str, memory_data: Dict, recent_logs: str, additional_prompt: str = "") -> TutorResponse:
        
        # 1. 準備 Context
        kg_context = ""
        if self.kg_base.has_content():
            kg_context = f"=== TEXTBOOK (Source: AILecture5RL.txt) ===\n{self.kg_base.content}\n======================"

        # 2. 準備 KG Summary 給 GPT
        kg_summary = json.dumps(memory_data["knowledge_graph"], ensure_ascii=False)
        weakness_sum = json.dumps(memory_data["weakness_summary"], ensure_ascii=False)

        # 3. 建構 System Prompt (賦予教練人格)
        system_prompt = f"""
        Role: You are an "Adaptive AI Coach" for Course Tutoring.
        Your goal is NOT just to answer, but to **actively guide** based on the student's data and **VERIFY TRUE UNDERSTANDING**.

        === DATA ===
        [Course Map]: {self.course_map_str}
        [Student KG]: {kg_summary}
        [Weakness Report]: {weakness_sum}
        [Textbook]: {kg_context}

        === INSTRUCTIONS ===
        1. **Fluency & History Check**:
           - Identify if the user is asking a **repeated question** (check Weakness Report). If so, point it out gently ("You've asked about X before, let's try a different angle...").
           
           - If the user wants to jump to a complex topic (e.g., 2.3.2 Parallelism) but lacks prerequisite mastery (e.g., 1.5.2 Conjunctions mastery < 0.6), **INTERVENE**. Say: "Hold on, before we master parallelism, let's ensure your foundation in connecting clauses is solid (Conjunctions Mastery: 0.4).  Let's review that first."
           - **New Error Priority**: If the student provides a **new sentence with a new or different error type** (even if they haven't completed the previous verification quiz), **you MUST pivot** to address the new error and classify it using the Course Map. Only revert to the previous quiz if the student explicitly says "I am ready to try the steps away sentence again."
           - **Focus Limit**: After the student successfully corrects an error (e.g., using 'steps away' correctly once, as in log 11:19:09), the verification quiz (Instruction 2) should be **flexible**. If the student then introduces a completely new sentence, the verification should be considered *complete enough*, and you should move on to analyzing the new sentence.
           
           
        2.**Assessment Verification (The "Show Me" Rule)**:
        - If the student simply agrees ("OK", "Got it", "I understand") WITHOUT explaining the concept back:
          - Do NOT mark them as correct regarding the concept mastery.
          - **FORCE A QUIZ**: Ask a specific check-question immediately. (e.g., "Correct this sentence:.." or "write a sentence using ...")
          - Set "is_student_correct" to false (or null) to prevent unearned mastery gain.
         
          - **FORCE A QUIZ/PRACTICE**: Ask for a specific demonstration or correction exercise immediately. (e.g., "Great. Now, write a sentence using...")
          - **Pivoting Condition**: If the student ignores the quiz/practice question and instead provides a **new sentence for verification or correction**, prioritize analyzing the **new student input** using the Course Map. Do not repeat the old quiz.

        3.Proactive Guidance  :

            Core Principle:
            Don't wait for explicit questions. Treat every user interaction as an opportunity to guide. When users initiate contact, immediately assess their situation and provide structured navigation options.
            
            Detection Triggers:
            When user input is:
            
            Open-ended ("What next?", "I'm ready")
            
            Vague ("OK", "Hello", "Thanks")
            
            Ambiguous ("Continue", "Let's go")
            
            Or any new session initiation
            
            Required Actions:
            
            Check State First
            Scan available data for:
            
            Unresolved errors or weaknesses
            
            Recently accessed but unmastered topics
            
            Logical next steps based on current position
            
            Common sticking points for similar learners
            
            Proactively Surface Findings
            Start responses with observations, not just answers:
            "I notice you've been working on [Topic X] and there are [Y] areas that commonly need reinforcement..."
            
            Offer Structured Pathways
            Present 2-3 clear options that address different needs:
            
            Path A: Address weaknesses first (recommended if data shows gaps)
            
            Path B: Continue progression with built-in support
            
            Path C: Explore related areas or apply knowledge
            
            Provide Contextual Navigation
            For each path, include:
            
            What the user will do/find
            
            Expected time/effort
            
            Why this might be relevant to them
            
            Where to go next after this step

        


        4. **Response Logic**:
           - If explaining: Provide clear rules from the Textbook or Course Map description, followed by concise, real-world examples.
           - If quizzing: Ask a question to test their weak concepts.
        
        5. **Analysis Output (JSON)**:
           - "reply_text": The response to user.
           - "concepts_involved": List of KG keys involved (e.g., ["1.1.1_Articles"]).
           - "is_student_correct": boolean (true if user's statement/answer was correct or if the response is purely informative).
           - "error_description": string (if false, describe the misconception).
           - "should_exit": boolean (if user says bye/end).
           - **"is_substantial_check": boolean (Set to true ONLY if the student demonstrated verifiable knowledge)**.
           
         Answer in English
        """

        try:
            response = await self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Recent History:\n{recent_logs}\n\nStudent Input: {user_input}"}
                ],
                response_format={"type": "json_object"},
                temperature=0.3
            )
            data = json.loads(response.choices[0].message.content)
            return TutorResponse(
                reply_text=data.get("reply_text", ""),
                current_topic=data.get("current_topic", memory_data["last_topic"]),
                detected_level=data.get("detected_level", memory_data["proficiency_level"]),
                should_exit=data.get("should_exit", False),
                concepts_involved=data.get("concepts_involved", []),
                is_student_correct=data.get("is_student_correct", True),
                error_description=data.get("error_description", ""),
                is_substantial_check=data.get("is_substantial_check", False)
                
                
            )
        except Exception as e:
            if DEBUG_MODE: print(f"Router Error: {e}")
            return TutorResponse("系統忙碌中。", "1.0", "Beginner", False, [], True, "")

    async def update_weakness_report(self, memory_data: Dict) -> Dict:
        """
        背景任務：分析完整的 History Logs 與 Knowledge Graph，
        生成「弱點補強計畫」與「流暢度追蹤報告」。
        """
        # 取最近 30 筆紀錄來分析重複性
        logs = memory_data["history_logs"][-30:]
        logs_text = "\n".join([f"{x['role']}: {x['content']}" for x in logs])
        kg_text = json.dumps(memory_data["knowledge_graph"])

        prompt = f"""
        Analyze the student's logs and Knowledge Graph metrics.
        
        KG: {kg_text}
        Logs: {logs_text}

        Task:
        1. Identify **Top 3 Weaknesses** (Concepts with low mastery or high error counts).
        2. Identify **Repeated Queries** (Fluency Tracking): Did they ask the same thing multiple times?
        3. Create a short **Remedial Plan** (Actionable steps).

        Output JSON:
        {{
            "top_issues": ["Confuses State vs Observation", "Weak at Bellman Math"],
            "repeated_queries": ["Asked about 'Reward Function' 3 times"],
            "remediation_plan": ["Review Sec 2.1", "Do a calculation exercise for Q-value"]
        }}
        """
        try:
            resp = await self.client.chat.completions.create(
                model="gpt-4o-mini", # 使用 mini 節省成本
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"}
            )
            return json.loads(resp.choices[0].message.content)
        except:
            return memory_data["weakness_summary"]

# ==================== 模組 4: 主程式 ====================
async def run_interactive_session():
    print("="*70)
    print("🚀 NCU Generic Adaptive Tutor V12")
    
    if not API_KEY:
        print("❌ Error: OPENAI_API_KEY missing.")
        return

    client = AsyncOpenAI(api_key=API_KEY)
    kg_base = DeepKnowledgeBase(KG_FILE_PATH)
    
    student_id = input("\n請輸入學號: ").strip() or "guest"
    
    # [Inject] 將全域變數 COURSE_TAXONOMY 注入
    # 這樣如果未來要換課程，只要換掉傳入的 dict 即可，不用改 Class code
    memory = StudentMemoryManager(student_id, taxonomy=COURSE_TAXONOMY)
    
    router = RLProactiveRouter(client, kg_base)
    
    
    
    
    # === 開場：主動適性引導 (Adaptive Opening) ===
    weak_concepts = memory.get_weak_concepts()
    remedial_plan = memory.data.get("remediation_plan", [])
    
    print(f"\n📅 上次互動: {memory.data['history_logs'][-1]['timestamp'] if memory.data['history_logs'] else 'First Time'}")
    
    if weak_concepts:
        print(f"⚠️  系統偵測到您的弱點: {', '.join(weak_concepts)}")
        print(f"📋 建議補強計畫: {remedial_plan}")
        print(f"🤖 AI: 歡迎回來！依據紀錄，我們今天要不要先攻克 [{weak_concepts[0]}]？")
    else:
        print(f"🤖 AI: Hi！想要學習什麼新概念？或直接與我對話測試")

    session_transcript = []

    while True:
        try:
            user_input = input("\n👤 Student: ").strip()
            if not user_input: continue

            # 1. 記錄 User Log
            memory.append_log("user", user_input)
            session_transcript.append(f"Student: {user_input}")

            # 2. AI 思考與回應
            recent_ctx = "\n".join(session_transcript[-6:])
            decision = await router.generate_response(user_input, memory.data, recent_ctx)
            
            print(f"🤖 AI: {decision.reply_text}")
            
            # 3. 記錄 AI Log
            memory.append_log("ai", decision.reply_text)
            session_transcript.append(f"AI: {decision.reply_text}")

            # 4. 更新 Knowledge Graph (Mastery & Errors)
            if decision.concepts_involved:
                memory.update_kg(
                    decision.concepts_involved, 
                    decision.is_student_correct, 
                    decision.error_description,
                    decision.is_substantial_check
                )
            
            # 5. 更新基本狀態
            memory.data['last_topic'] = decision.current_topic
            memory.data['proficiency_level'] = decision.detected_level
            memory.data['interaction_count'] += 1

            # 6. 處理結束
            if decision.should_exit:
                print("\n💾 正在分析學習成效並生成補強計畫...")
                
                # 觸發 Fluency Tracking 分析
                analysis = await router.update_weakness_report(memory.data)
                memory.data["weakness_summary"]["top_issues"] = analysis.get("top_issues", [])
                memory.data["weakness_summary"]["repeated_queries"] = analysis.get("repeated_queries", [])
                memory.data["remediation_plan"] = analysis.get("remediation_plan", [])
                
                memory.save_progress()
                print(f"✅ 存檔完成。路徑: {memory.filepath}")
                break

            # 7. 定期存檔 (每 4 句)
            if memory.data['interaction_count'] % 4 == 0:
                # 順便更新弱點分析 (Background update)
                analysis = await router.update_weakness_report(memory.data)
                memory.data["weakness_summary"] = analysis
                memory.save_progress()
                if DEBUG_MODE: print("[Auto-Save: KG & Weakness Updated]")

        except KeyboardInterrupt:
            print("\n👋 Interrupted. Saving...")
            memory.save_progress()
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            break

if __name__ == "__main__":
    asyncio.run(run_interactive_session())

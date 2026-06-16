"""
量化评测脚本
============
评估 RAG 系统的各项性能指标。

使用方法：
  python evaluate.py

前置条件：
  1. FastAPI 后端已启动: uvicorn backend.main:app --port 8000
  2. 已上传测试文档: data/test_doc_ai_basics.txt

评测维度：
  1. 检索质量 — 检索到的文档块是否与问题相关
  2. 回答准确性 — LLM 回答是否基于文档内容
  3. 响应性能 — 端到端响应时间
  4. 溯源完整性 — 引用来源是否准确标注
"""

import os
import sys
import json
import time
import statistics
from datetime import datetime
from typing import List, Dict, Tuple

import requests

# ========== 配置 ==========
BACKEND_URL = os.environ.get("RAG_BACKEND_URL", "http://localhost:8000")
API_PREFIX = "/api/v1"
TEST_DOC_PATH = os.path.join(os.path.dirname(__file__), "data", "test_doc_ai_basics.txt")


def api_url(path: str) -> str:
    return f"{BACKEND_URL}{API_PREFIX}{path}"


# ========== 测试数据集 ==========
# 每个测试用例包含：问题、期望的答案关键词、期望检索到的关键词
TEST_CASES = [
    {
        "id": 1,
        "question": "什么是机器学习？",
        "expected_keywords": ["机器学习", "数据", "学习规律", "监督学习", "无监督学习", "强化学习"],
        "min_matched_keywords": 2,
        "category": "基础概念",
    },
    {
        "id": 2,
        "question": "监督学习和无监督学习有什么区别？",
        "expected_keywords": ["监督学习", "标签", "无监督学习", "标签", "标记"],
        "min_matched_keywords": 2,
        "category": "概念对比",
    },
    {
        "id": 3,
        "question": "什么是RAG？它的全称是什么？",
        "expected_keywords": ["RAG", "检索增强生成", "Retrieval-Augmented Generation", "信息检索", "文本生成"],
        "min_matched_keywords": 2,
        "category": "基础概念",
    },
    {
        "id": 4,
        "question": "大语言模型有哪些局限性？",
        "expected_keywords": ["知识截止日期", "幻觉", "Hallucination", "训练数据", "编造"],
        "min_matched_keywords": 2,
        "category": "概念理解",
    },
    {
        "id": 5,
        "question": "RAG如何解决大模型的幻觉问题？",
        "expected_keywords": ["减少幻觉", "开卷考试", "外部知识库", "有据可查", "追溯"],
        "min_matched_keywords": 2,
        "category": "原理理解",
    },
    {
        "id": 6,
        "question": "卷积神经网络和循环神经网络分别擅长处理什么？",
        "expected_keywords": ["卷积神经网络", "图像", "CNN", "循环神经网络", "RNN", "序列"],
        "min_matched_keywords": 2,
        "category": "概念对比",
    },
    {
        "id": 7,
        "question": "Transformer架构的核心创新是什么？",
        "expected_keywords": ["Transformer", "自注意力", "Self-Attention", "2017", "Attention is All You Need"],
        "min_matched_keywords": 2,
        "category": "技术细节",
    },
    {
        "id": 8,
        "question": "RAG系统在企业中有哪些应用场景？",
        "expected_keywords": ["企业知识库", "客服", "法律文档", "医疗", "华为", "字节跳动"],
        "min_matched_keywords": 2,
        "category": "应用场景",
    },
    {
        "id": 9,
        "question": "BGE嵌入模型有什么特点？",
        "expected_keywords": ["BGE", "BAAI", "中文", "智源", "轻量", "100MB"],
        "min_matched_keywords": 2,
        "category": "技术细节",
    },
    {
        "id": 10,
        "question": "FAISS支持哪些索引结构？各有什么特点？",
        "expected_keywords": ["FAISS", "Flat", "IVF", "HNSW", "暴力搜索", "聚类"],
        "min_matched_keywords": 2,
        "category": "技术细节",
    },
]


def check_backend() -> bool:
    """检查后端是否运行"""
    try:
        resp = requests.get(f"{BACKEND_URL}/api/v1/health", timeout=5)
        return resp.status_code == 200
    except Exception:
        return False


def upload_test_document() -> bool:
    """上传测试文档"""
    if not os.path.exists(TEST_DOC_PATH):
        print(f"[错误] 测试文档不存在: {TEST_DOC_PATH}")
        return False

    print(f"[上传] 测试文档: {os.path.basename(TEST_DOC_PATH)}")

    try:
        with open(TEST_DOC_PATH, "rb") as f:
            files = {"file": (os.path.basename(TEST_DOC_PATH), f, "text/plain")}
            resp = requests.post(api_url("/documents/upload"), files=files, timeout=120)

        if resp.status_code == 200:
            data = resp.json()
            print(f"  [✓] 上传成功: {data.get('chunk_count', 0)} 个文档块")
            return True
        else:
            print(f"  [✗] 上传失败: {resp.status_code} — {resp.text}")
            return False
    except Exception as e:
        print(f"  [✗] 上传异常: {e}")
        return False


def evaluate_retrieval(test_case: Dict) -> Dict:
    """
    评估检索质量。
    检查检索到的文档块是否包含期望的关键词。
    """
    try:
        resp = requests.post(
            api_url("/chat/query"),
            json={"question": test_case["question"]},
            timeout=120,
        )
        if resp.status_code != 200:
            return {"success": False, "error": f"HTTP {resp.status_code}"}

        data = resp.json()

    except Exception as e:
        return {"success": False, "error": str(e)}

    # 分析检索来源
    sources = data.get("sources", [])
    all_source_texts = " ".join([s.get("content", "") for s in sources])
    all_source_scores = [s.get("score", 0) for s in sources]

    # 关键词匹配
    matched = []
    unmatched = []
    for keyword in test_case["expected_keywords"]:
        if keyword.lower() in all_source_texts.lower():
            matched.append(keyword)
        else:
            unmatched.append(keyword)

    # 计算检索分数
    retrieval_score = len(matched) / len(test_case["expected_keywords"]) if test_case["expected_keywords"] else 0

    return {
        "success": True,
        "test_id": test_case["id"],
        "question": test_case["question"][:60],
        "category": test_case.get("category", ""),
        "matched_keywords": matched,
        "unmatched_keywords": unmatched,
        "retrieval_score": round(retrieval_score, 3),
        "avg_source_score": round(statistics.mean(all_source_scores), 3) if all_source_scores else 0,
        "max_source_score": round(max(all_source_scores), 3) if all_source_scores else 0,
        "sources_count": len(sources),
        "answer_length": len(data.get("answer", "")),
        "response_time_ms": data.get("response_time_ms", 0),
    }


def evaluate_answer_quality(test_case: Dict) -> Dict:
    """
    评估回答质量。
    检查 LLM 回答是否包含期望的关键词。
    """
    try:
        resp = requests.post(
            api_url("/chat/query"),
            json={"question": test_case["question"]},
            timeout=120,
        )
        if resp.status_code != 200:
            return {"success": False, "error": f"HTTP {resp.status_code}"}

        data = resp.json()
    except Exception as e:
        return {"success": False, "error": str(e)}

    answer = data.get("answer", "")

    # 回答是否包含文档中的关键词
    matched = []
    unmatched = []
    for keyword in test_case["expected_keywords"]:
        if keyword.lower() in answer.lower():
            matched.append(keyword)
        else:
            unmatched.append(keyword)

    answer_score = len(matched) / len(test_case["expected_keywords"]) if test_case["expected_keywords"] else 0

    # 幻觉检测：检查是否出现拒绝性回答或编造标志
    refusal_phrases = ["无法回答", "没有相关信息", "资料中未提及", "根据现有资料无法回答"]
    is_refusal = any(phrase in answer for phrase in refusal_phrases)

    return {
        "success": True,
        "test_id": test_case["id"],
        "question": test_case["question"][:60],
        "category": test_case.get("category", ""),
        "answer_keywords_matched": matched,
        "answer_keywords_unmatched": unmatched,
        "answer_score": round(answer_score, 3),
        "is_refusal": is_refusal,
        "answer_preview": answer[:150],
        "answer_length": len(answer),
        "response_time_ms": data.get("response_time_ms", 0),
    }


def evaluate_pure_llm_baseline() -> Dict:
    """
    纯 LLM 基准测试（无 RAG）。
    直接询问 Ollama 问题，不经过文档检索。

    注意：这个测试需要 Ollama 运行。如果 Ollama 不可用，跳过此项。
    """
    import urllib.request

    results = []
    for tc in TEST_CASES[:5]:  # 只测前5个减少时间
        try:
            prompt = f"请回答以下问题：{tc['question']}\n\n（如果你不确定答案，请如实告知。）"

            payload = json.dumps({
                "model": "qwen2.5:0.5b",
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.3, "num_predict": 512},
            }).encode("utf-8")

            req = urllib.request.Request(
                "http://localhost:11434/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
            )

            start = time.time()
            with urllib.request.urlopen(req, timeout=60) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            elapsed = int((time.time() - start) * 1000)

            answer = result.get("response", "")

            # 关键词匹配
            matched = [kw for kw in tc["expected_keywords"] if kw.lower() in answer.lower()]
            score = len(matched) / len(tc["expected_keywords"]) if tc["expected_keywords"] else 0

            results.append({
                "test_id": tc["id"],
                "question": tc["question"][:60],
                "keyword_match_score": round(score, 3),
                "matched_keywords": matched,
                "total_keywords": len(tc["expected_keywords"]),
                "response_time_ms": elapsed,
                "answer_preview": answer[:150],
            })

        except Exception as e:
            results.append({
                "test_id": tc["id"],
                "question": tc["question"][:60],
                "error": str(e),
            })

    if not results:
        return {"available": False, "results": []}

    scores = [r.get("keyword_match_score", 0) for r in results]
    times = [r.get("response_time_ms", 0) for r in results if r.get("response_time_ms")]

    return {
        "available": True,
        "test_count": len(results),
        "avg_keyword_match": round(statistics.mean(scores), 3) if scores else 0,
        "avg_response_time_ms": round(statistics.mean(times)) if times else 0,
        "results": results,
    }


def print_separator(title: str):
    """打印分隔标题"""
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def main():
    print_separator("🔬 企业级 RAG 系统 — 量化评测报告")
    print(f"  评测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  后端地址: {BACKEND_URL}")
    print(f"  测试用例数: {len(TEST_CASES)}")
    print()

    # 1. 检查后端
    print("[1/5] 检查后端连接...")
    if not check_backend():
        print("  ✗ 后端未启动！请先运行: uvicorn backend.main:app --port 8000")
        sys.exit(1)
    print("  ✓ 后端连接正常")

    # 2. 上传测试文档
    print("\n[2/5] 准备测试文档...")
    upload_test_document()

    # 3. 检索质量评测
    print("\n[3/5] 检索质量评测...")
    retrieval_results = []
    for tc in TEST_CASES:
        result = evaluate_retrieval(tc)
        retrieval_results.append(result)
        if result.get("success"):
            print(f"  [{result['category']}] Q{result['test_id']}: "
                  f"检索分={result['retrieval_score']:.2%} "
                  f"({len(result['matched_keywords'])}/{len(tc['expected_keywords'])}关键词命中) "
                  f"平均相关度={result['avg_source_score']:.3f}")

    # 4. 回答质量评测
    print("\n[4/5] 回答质量评测...")
    answer_results = []
    for tc in TEST_CASES:
        result = evaluate_answer_quality(tc)
        answer_results.append(result)
        if result.get("success"):
            refusal_mark = " ⚠️拒答" if result.get("is_refusal") else ""
            print(f"  [{result['category']}] Q{result['test_id']}: "
                  f"回答分={result['answer_score']:.2%} "
                  f"({len(result['answer_keywords_matched'])}/{len(tc['expected_keywords'])}关键词命中)"
                  f"{refusal_mark} "
                  f"⏱️{result['response_time_ms']}ms")

    # 5. 纯 LLM 基准对比
    print("\n[5/5] 纯 LLM 基准测试（无 RAG）...")
    baseline = evaluate_pure_llm_baseline()
    if baseline.get("available"):
        print(f"  纯LLM平均关键词匹配率: {baseline['avg_keyword_match']:.2%}")
        print(f"  纯LLM平均响应时间: {baseline['avg_response_time_ms']}ms")
    else:
        print("  ⚠️ Ollama 不可用，跳过基准测试")

    # ===== 汇总报告 =====
    print_separator("📊 汇总报告")

    # 检索质量汇总
    ret_scores = [r["retrieval_score"] for r in retrieval_results if r.get("success")]
    ret_times = [r["response_time_ms"] for r in retrieval_results if r.get("success") and r.get("response_time_ms")]
    avg_source_scores = [r["avg_source_score"] for r in retrieval_results if r.get("success")]

    print("\n📁 检索质量:")
    print(f"  平均检索分: {statistics.mean(ret_scores):.2%}" if ret_scores else "  (无数据)")
    print(f"  平均来源相关度: {statistics.mean(avg_source_scores):.3f}" if avg_source_scores else "  (无数据)")
    print(f"  来源数(平均): {statistics.mean([r['sources_count'] for r in retrieval_results if r.get('success')]):.1f}" if retrieval_results else "  (无数据)")

    # 回答质量汇总
    ans_scores = [r["answer_score"] for r in answer_results if r.get("success")]
    refusal_count = sum(1 for r in answer_results if r.get("is_refusal"))

    print("\n💬 回答质量:")
    print(f"  平均回答分: {statistics.mean(ans_scores):.2%}" if ans_scores else "  (无数据)")
    print(f"  拒答率: {refusal_count}/{len(answer_results)} ({refusal_count/len(answer_results):.1%})" if answer_results else "  (无数据)")

    # 性能汇总
    all_times = ret_times + [r.get("response_time_ms", 0) for r in answer_results if r.get("success") and r.get("response_time_ms")]
    if all_times:
        print("\n⏱️ 性能指标:")
        print(f"  平均响应时间: {statistics.mean(all_times):.0f}ms")
        print(f"  中位响应时间: {statistics.median(all_times):.0f}ms")
        print(f"  最快响应: {min(all_times)}ms")
        print(f"  最慢响应: {max(all_times)}ms")

    # RAG vs 纯LLM 对比
    if baseline.get("available") and ans_scores:
        rag_avg = statistics.mean(ans_scores)
        llm_avg = baseline["avg_keyword_match"]
        improvement = rag_avg - llm_avg
        print(f"\n📈 RAG 提升效果:")
        print(f"  RAG 回答分: {rag_avg:.2%}")
        print(f"  纯LLM回答分: {llm_avg:.2%}")
        print(f"  绝对提升: {improvement:.2%} ({improvement*100:.1f} 个百分点)")

    # 保存报告 JSON
    report = {
        "evaluation_time": datetime.now().isoformat(),
        "test_cases_count": len(TEST_CASES),
        "retrieval_quality": {
            "avg_score": round(statistics.mean(ret_scores), 3) if ret_scores else None,
            "avg_source_relevance": round(statistics.mean(avg_source_scores), 3) if avg_source_scores else None,
        },
        "answer_quality": {
            "avg_score": round(statistics.mean(ans_scores), 3) if ans_scores else None,
            "refusal_rate": f"{refusal_count}/{len(answer_results)}",
        },
        "performance": {
            "avg_response_time_ms": round(statistics.mean(all_times)) if all_times else None,
            "median_response_time_ms": round(statistics.median(all_times)) if all_times else None,
        },
        "rag_vs_llm": {
            "rag_score": round(statistics.mean(ans_scores), 3) if ans_scores else None,
            "pure_llm_score": baseline.get("avg_keyword_match"),
            "improvement_percentage_points": round((statistics.mean(ans_scores) - baseline["avg_keyword_match"]) * 100, 1) if ans_scores and baseline.get("avg_keyword_match") else None,
        } if baseline.get("available") else {},
        "details": {
            "retrieval": retrieval_results,
            "answer_quality": answer_results,
            "baseline": baseline.get("results", []),
        },
    }

    report_path = os.path.join(os.path.dirname(__file__), "data", "evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n📝 完整报告已保存至: {report_path}")
    print_separator("评测完成")

    return report


if __name__ == "__main__":
    main()

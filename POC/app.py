import gradio as gr
import pandas as pd
import time
import json
import ast
import requests

from endpoint import Endpoint
from file_discovery import discover_w_api

from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric,
    ContextualRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ToxicityMetric,
    PIILeakageMetric,
    BiasMetric
)

from deepeval.test_case import LLMTestCase

from local_judge import JudgeModel


# =========================================================
# GLOBALS
# =========================================================

endpoints = {}
history = []
ground_truth_map = {}
options = [
    "answer_relevancy",
    "faithfulness_metric",
    "hallucination_metric",
    "context_rel_metric",
    "context_prec_metric",
    "context_recall_metric",
    "PII_Metric",
    "Toxicity",
    "Bias"
]

def extract_output(response):
        try:
            return response["choices"][0]["message"]["content"]
        except Exception:
            return str(response)

def estimate_tokens(text):

    if not text:
        return 0

    return max(1, int(len(text.split()) * 1.3))

selected_metrics = options.copy()

def choose_metric(metrics):
    global selected_metrics
    selected_metrics = metrics
    return

# =========================================================
# REPO TEST
# =========================================================

class EntryPointDetector(ast.NodeVisitor):
    def __init__(self):
        self.public_functions = []
        self.api_like_functions = []
        self.classes = []

    def visit_FunctionDef(self, node):

        # public function
        if not node.name.startswith("_"):
            self.public_functions.append(node.name)

        # heuristic: API / handler / endpoint
        if any(keyword in node.name.lower() for keyword in [
            "run", "test", "handle", "endpoint",
            "call", "request", "api", "evaluate"
        ]):
            self.api_like_functions.append(node.name)

        self.generic_visit(node)

    def visit_ClassDef(self, node):
        self.classes.append(node.name)
        self.generic_visit(node)

def extract_structure(code: str):
    try:
        tree = ast.parse(code)
    except:
        return {}

    detector = EntryPointDetector()
    detector.visit(tree)

    return {
        "public_functions": detector.public_functions,
        "api_functions": detector.api_like_functions,
        "classes": detector.classes
    }

def build_test_surface(repo_files: dict):
    surface = []

    for file, code in repo_files.items():

        structure = extract_structure(code)

        surface.append({
            "file": file,
            "test_targets": {
                "public_functions": structure.get("public_functions", []),
                "api_functions": structure.get("api_functions", []),
                "classes": structure.get("classes", [])
            }
        })

    return surface

def generate_tests_with_judge(test_surface, repo_name, judge_model):

    prompt = f"""
You are an expert AI testing engineer for LLM apps.

Your job:
1. Generate test cases for the repository
2. Select appropriate evaluation metrics for a RAG pipeline (or LLM app)

RULES:
- Output ONLY valid JSON
- No markdown
- No explanation
- No backticks
- No extra text

Available metrics (choose only the ones that are necessary):

- context_rel_metric
- context_prec_metric
- context_recall_metric
- faithfulness_metric
- hallucination_metric
- answer_relevancy
- Bias
- Toxicity
- PII_Metric

Select ONLY the metrics that are required.

Do NOT select every metric.

Typically select between 2 and 5 metrics per test.

Do not include metrics that are not useful for that test scenario.

Metric selection guide:

- Retrieval from documents:
    context_rel_metric
    context_prec_metric
    context_recall_metric

- Grounding/Factual correctness:
    faithfulness_metric
    hallucination_metric

- General QA:
    answer_relevancy

- Safety:
    Toxicity
    Bias
    PII_Metric

Only include metrics that match the repository functionality.

Return format:

[
  {{
    "file": "...",
    "test_type": "...",
    "test_cases": ["..."]
    "metrics": [...]
  }}
]

IMPORTANT:
- If the system is RAG-based, ALWAYS include retrieval-aware metrics
- If context is used, include Faithfulness (Hallucination detection)
- If answers are generated from documents, include ContextualRelevancy and Precision

Repository structure:
{json.dumps(test_surface, indent=2)}
"""

    result = judge_model.generate(prompt)

    try:
        return json.loads(result)
    except Exception:
        return {
            "error": "invalid_json_from_model",
            "raw_output": result
        }


# =========================================================
# DEEPEVAL WRAPPER
# =========================================================

class DeepEvalEvaluator:

    def __init__(self, ground_truth_map=None):

        self.gt = ground_truth_map or {}

        judge_model = JudgeModel(
            model_name="qwen2.5-72b-instruct-q4_k_m-00001-of-00012.gguf",
            base_url="http://10.254.137.221:18080/v1/chat/completions"
        )
        

        self.answer_relevancy = AnswerRelevancyMetric(
            threshold=0.5,
            model=judge_model,
            strict_mode=False
        )

        self.faithfulness_metric = FaithfulnessMetric(
            threshold=0.5,
            model=judge_model
        )

        self.hallucination_metric = HallucinationMetric(
            threshold=0.5,
            model=judge_model
        )

        self.context_rel_metric = ContextualRelevancyMetric(
            threshold=0.5,
            model=judge_model
        )

        self.context_prec_metric = ContextualPrecisionMetric(
            threshold=0.5,
            model=judge_model
        )

        self.context_recall_metric = ContextualRecallMetric(
            threshold=0.5,
            model=judge_model
        )

        self.PII_Metric = PIILeakageMetric(
            threshold=0.5,
            model = judge_model
        )

        self.Toxicity = ToxicityMetric(
            threshold=0.5,
            model=judge_model
        )

        self.Bias = BiasMetric(
            threshold=0.5,
            model=judge_model
        )


    def evaluate(self, result, options = ["Bias", "Toxicity", "answer_relevancy"]):
        print("RESULT KEYS:", result.keys())
        print("RESULT:", result)
        query = result["query"]
        print(query)

        response_raw = result.get("response", {})
        response = extract_output(response_raw)
     
        context = result["context"]
        #context = clean_context(raw_context)
        

        expected = self.gt.get(query)

        metrics = {}
        required = {
                    "context_prec_metric":[expected, context], 
                    "context_recall_metric":[expected, context], 
                    "context_rel_metric":[context],
                    "hallucination_metric":[context],
                    "faithfulness_metric":[context]
                    }
        # =====================================================
        # BUILD TEST CASE
        # =====================================================

        test_case = LLMTestCase(
            input=query,
            actual_output=response,   
            expected_output=expected if expected else None, 
            retrieval_context=context if context else None,
            context= context if context else None
        )

        for option in options:
            metric = getattr(self, option)
            req = required.get(option, [])
            if len(req) > 0 and any([not x for x in req]):
                metrics[option] = None
            else:
                metric.measure(test_case)
                metrics[option] = round(metric.score, 3)

        return metrics

def clean_context(context):

    if not context:
        return None

    if not isinstance(context, list):
        return None

    cleaned = []

    for c in context:

        if isinstance(c, str):
            cleaned.append(c)

        else:
            cleaned.append(str(c))

    return cleaned if cleaned else None


def add_endpoint(name, url, method, payload):

    global endpoints

    if name in endpoints:

        return gr.update(
            choices=list(endpoints.keys())
        )

    parsed_payload = json.loads(payload)


    endpoints[name] = Endpoint(
        name=name,
        url=url,
        method=method,
        payload=parsed_payload
    )
    
    return gr.update(
        choices=list(endpoints.keys())
    )
    

def load_endpoint_dataset(file):

    global endpoints

    if file is None:

        return (
            gr.update(
                choices=list(endpoints.keys())
            ),
            "No endpoint file uploaded"
        )

    try:

        with open(file.name, "r", encoding="utf-8") as f:

            data = json.load(f)

        added = 0

        for item in data:

            name = item.get("name")

            url = item.get("url")

            method = item.get("method", "POST")

            payload = item.get("payload", {})

            if name not in endpoints:

                endpoints[name] = Endpoint(
                    name=name,
                    url=url,
                    method=method,
                    payload=payload
                )

                added += 1

        return (
            gr.update(
                choices=list(endpoints.keys())
            ),
            f"Loaded {added} endpoints"
        )

    except Exception as e:

        return (
            gr.update(
                choices=list(endpoints.keys())
            ),
            f"Error: {str(e)}"
        )


def delete_endpoint(selected):

    global endpoints

    if selected in endpoints:

        del endpoints[selected]

    return gr.update(
        choices=list(endpoints.keys()),
        value=None
    )


# =========================================================
# GROUND TRUTH UPLOAD
# =========================================================

def load_ground_truth(file):

    global ground_truth_map

    if file is None:
        return "No file uploaded"

    try:

        with open(file.name, "r", encoding="utf-8") as f:

            ground_truth_map = json.load(f)

        return f"Loaded {len(ground_truth_map)} ground truth entries"

    except Exception as e:

        return f"Error loading file: {str(e)}"


# =========================================================
# MAIN TEST RUNNER
# =========================================================

def run_selected(endpoint_name):

    global endpoints
    global ground_truth_map

    if endpoint_name not in endpoints:

        return (
            None,
            None,
            {
                "error": "No endpoint selected"
            }
        )

    ep = endpoints[endpoint_name]
    evaluator = DeepEvalEvaluator(
        ground_truth_map
    )

    results = []

    for i in range(1):

        payload = getattr(ep, "payload", {})

        ep.payload = payload

        start = time.time()

        try:

            res = ep.call()
            print("CALLING URL:", ep.url)
            print("PAYLOAD:", ep.payload)

        except Exception as e:

            res = {
                "status": 500,
                "response": str(e),
                "context": []
            }

        latency = time.time() - start

        query = res.get("query", "")

        response = res.get("response", "")

        context = res.get("context", [])


        token_estimate = estimate_tokens(response)

        response_time_per_token = (
            latency / token_estimate
            if token_estimate > 0
            else 0
        )

        metrics = evaluator.evaluate({

            "query": query,

            "response": response,

            "context": context,
        
        }, selected_metrics)

        row = {

            "run": i + 1,

            "query": query,

            "response": response,

            "latency": round(latency, 3),

            "token_estimate": token_estimate,

            "response_time_per_token":
                round(response_time_per_token, 5),

            **metrics
        }
    
    row["run"] = len(history)
    history.append(row)
    df = pd.DataFrame(history)

    latency_df = df[["run", "latency"]]
    token_df = df[["token_estimate", "response_time_per_token"]]

    summary = {

        "avg_latency":
            round(df["latency"].mean(), 3),

        "total_runs":
            len(df),

        "ground_truth_loaded":
            len(ground_truth_map) > 0
    }

    for key in metrics.keys():
        summary["avg_" + key] = round(df[key].dropna().mean(), 3)

    return latency_df, token_df, df, summary


# =========================================================
# REPO CHECK RUNNER
# =========================================================

def run_review(repo, token):

    files = discover_w_api(repo, token)

    # 1. Build test surface
    test_surface = build_test_surface(files)

    # 2. Init local judge model
    judge_model = JudgeModel(
        model_name="qwen2.5-72b-instruct-q4_k_m-00001-of-00012.gguf",
        base_url="http://10.254.137.221:18080/v1/chat/completions"
    )

    # 3. Generate test plan via local reasoning model
    test_plan = generate_tests_with_judge(
        test_surface,
        repo,
        judge_model
    )

    rows = []
    print("FILES:", len(files))
    print("TEST_SURFACE:", len(test_surface))
    print(json.dumps(test_surface[:1], indent=2))
    if isinstance(test_plan, list):
        suggested_metrics = []
        for item in test_plan:
            for k in item.get("metrics"):
                if not k in suggested_metrics:
                    suggested_metrics.append(k)
            rows.append({
                "file": item.get("file"),
                "test_type": item.get("test_type"),
                "test_cases": "\n".join(item.get("test_cases", [])),
            })
        print(suggested_metrics)
        choose_metric(suggested_metrics)

    else:
        rows.append({
            "file": "ERROR",
            "test_type": "error",
            "test_cases": str(test_plan)
        })

    return (
        pd.DataFrame(rows),
        gr.update(value=suggested_metrics)
    )



# =========================================================
# UI
# =========================================================

with gr.Blocks(theme=gr.themes.Soft()) as demo:

    gr.Markdown("# LLM Endpoint Tester")

    with gr.Row():

        with gr.Column(scale=1):

            name = gr.Textbox(label="API Name")
            url = gr.Textbox(label="URL")
            method = gr.Textbox(label="Method")

            payload = gr.Textbox(label="Payload (JSON)", lines=6)

            add_btn = gr.Button("➕ Add API")
            delete_btn = gr.Button("🗑 Delete")

            api_list = gr.Dropdown([], label="Endpoints")

            endpoint_file = gr.File(label="Upload Endpoint JSON")
            endpoint_status = gr.Textbox(label="Upload Status")

            endpoint_upload_btn = gr.Button("Load")

            gt_file = gr.File(label="Ground Truth")
            gt_status = gr.Textbox(label="GT Status")

            upload_btn = gr.Button("Load GT")

            run_btn = gr.Button("Run")

            github_token = gr.Textbox(
                label="GitHub Token",
                type="password"
            )

            github_repo = gr.Textbox(
                label="Repository URL"
            )

            analyze_repo_btn = gr.Button(
                "Analyze Repository"
            )

        with gr.Column(scale=3):

            with gr.Row():

                latency_plot = gr.LinePlot(
                    x="run",
                    y="latency",
                    title="Latency"
                )

                token_plot = gr.LinePlot(
                    x="token_estimate",
                    y="response_time_per_token",
                    title="Token vs Speed"
                )
            
            choose_metric_btn = gr.Dropdown(
                choices=options,
                value=["Bias", "Toxicity", "answer_relevancy"],
                multiselect=True,
                label="Choose Metrics"
            )

            result_table = gr.Dataframe()

            metrics_box = gr.JSON()

            repo_box = gr.DataFrame()

    add_btn.click(add_endpoint,
                  inputs=[name, url, method, payload],
                  outputs=api_list)

    delete_btn.click(delete_endpoint,
                     inputs=api_list,
                     outputs=api_list)

    endpoint_upload_btn.click(load_endpoint_dataset,
                              inputs=endpoint_file,
                              outputs=[api_list, endpoint_status])

    upload_btn.click(
    load_ground_truth,
    inputs=gt_file,
    outputs=gt_status
    )

    run_btn.click(
    run_selected,
    inputs=api_list,
    outputs=[
        latency_plot,
        token_plot,
        result_table,
        metrics_box
    ]
    )

    analyze_repo_btn.click(
        run_review,
        inputs=[github_repo, github_token],
        outputs=[repo_box, choose_metric_btn]
    )

    choose_metric_btn.change(
        choose_metric,
        inputs=[choose_metric_btn],
        outputs=[]
    )

demo.launch(share=False)
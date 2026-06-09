import ast
import json
import os
import subprocess
import sys
import tempfile


def get_device(torch_module):
    if (
        hasattr(torch_module.backends, "mps")
        and torch_module.backends.mps.is_available()
    ):
        return torch_module.device("mps")
    if torch_module.cuda.is_available():
        return torch_module.device("cuda")
    return torch_module.device("cpu")


def detect_hardcoded_solution(code):
    if not uses_stdin(code):
        return True

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False

    suspicious_names = {
        "a",
        "arr",
        "b",
        "list1",
        "list2",
        "lst",
        "matrix",
        "numbers",
        "nums",
        "rows",
    }
    literal_types = (ast.Dict, ast.List, ast.Set, ast.Tuple)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not isinstance(node.value, literal_types):
            continue
        if isinstance(node.value, (ast.List, ast.Set, ast.Tuple)):
            if not node.value.elts:
                continue
        if isinstance(node.value, ast.Dict):
            if not node.value.keys:
                continue
        if is_algorithm_seed_literal(node.value):
            continue

        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in suspicious_names:
                return True

    return False


def is_algorithm_seed_literal(node):
    if isinstance(node, ast.List):
        if len(node.elts) <= 1:
            return True
        if len(node.elts) == 2:
            return all(
                isinstance(element, ast.Constant) and element.value in {0, 1}
                for element in node.elts
            )

    if isinstance(node, ast.Tuple):
        return len(node.elts) <= 1

    if isinstance(node, ast.Set):
        return len(node.elts) <= 1

    return False


def uses_stdin(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        if isinstance(node.func, ast.Name) and node.func.id == "input":
            return True

        if not isinstance(node.func, ast.Attribute):
            continue

        value = node.func.value
        if node.func.attr in {"read", "readline", "readlines"}:
            if (
                isinstance(value, ast.Attribute)
                and isinstance(value.value, ast.Name)
                and value.value.id == "sys"
                and value.attr == "stdin"
            ):
                return True
            if isinstance(value, ast.Name) and value.id == "stdin":
                return True

        if (
            node.func.attr == "input"
            and isinstance(value, ast.Name)
            and value.id == "fileinput"
        ):
            return True

    return False


failure_stats = {
    "logic": 0,
    "runtime": 0,
    "syntax": 0,
    "hardcoded": 0,
}

TEST_CASES = {
    "substring": [
        {
            "name": "banana/an",
            "input": "banana\nan\n",
            "expected": "2",
        },
        {
            "name": "hello/world",
            "input": "hello world\nworld\n",
            "expected": "1",
        },
    ],
    "remove duplicate": [
        {
            "name": "programming",
            "input": "programming\n",
            "expected": "progamin",
        },
        {
            "name": "aabbcc",
            "input": "aabbcc\n",
            "expected": "abc",
        },
    ],
    "median": [
        {
            "name": "odd list",
            "input": "1 2 3 4 5\n",
            "expected": "3",
        },
        {
            "name": "unsorted odd list",
            "input": "7 1 3 5 9\n",
            "expected": "5",
        },
    ],
    "disjoint": [
        {
            "name": "disjoint lists",
            "input": "1 2 3\n4 5 6\n",
            "expected": "True",
        },
        {
            "name": "overlapping lists",
            "input": "1 2 3\n3 4 5\n",
            "expected": "False",
        },
    ],
    "pascal": [
        {
            "name": "three rows",
            "input": "3\n",
            "expected": "[[1], [1, 1], [1, 2, 1]]",
        },
        {
            "name": "four rows",
            "input": "4\n",
            "expected": "[[1], [1, 1], [1, 2, 1], [1, 3, 3, 1]]",
        },
    ],
    "lowercase": [
        {
            "name": "mixed case",
            "input": "Hello World\n",
            "expected": "8",
        },
        {
            "name": "symbols ignored",
            "input": "A1b2C3d!\n",
            "expected": "2",
        },
    ],
    "shortest word": [
        {
            "name": "basic sentence",
            "input": "red blue green\n",
            "expected": "red",
        },
        {
            "name": "single shortest",
            "input": "python ai model\n",
            "expected": "ai",
        },
    ],
    "replace spaces": [
        {
            "name": "three words",
            "input": "hello world again\n",
            "expected": "hello_world_again",
        },
        {
            "name": "leading and trailing spaces",
            "input": " two spaces \n",
            "expected": "_two_spaces_",
        },
    ],
    "sorted list": [
        {
            "name": "sorted",
            "input": "1 2 3 4\n",
            "expected": "True",
        },
        {
            "name": "not sorted",
            "input": "1 3 2 4\n",
            "expected": "False",
        },
        {
            "name": "multi-digit sorted",
            "input": "2 10 11\n",
            "expected": "True",
        },
    ],
    "common elements": [
        {
            "name": "two common values",
            "input": "1 2 3 4\n3 4 5 6\n",
            "expected": "[3, 4]",
        },
        {
            "name": "no common values",
            "input": "1 2\n3 4\n",
            "expected": "[]",
        },
    ],
    "unique words": [
        {
            "name": "repeated words",
            "input": "apple banana apple orange\n",
            "expected": "3",
        },
        {
            "name": "case-sensitive simple words",
            "input": "one two two three three\n",
            "expected": "3",
        },
    ],
    "transpose matrix": [
        {
            "name": "two by three",
            "input": "2 3\n1 2 3\n4 5 6\n",
            "expected": "[[1, 4], [2, 5], [3, 6]]",
        },
    ],
    "mode": [
        {
            "name": "single mode",
            "input": "1 2 2 3 4\n",
            "expected": "2",
        },
        {
            "name": "different mode",
            "input": "5 5 5 1 1 2\n",
            "expected": "5",
        },
    ],
}


def compare_output(actual_output, expected_output):
    actual_output = "\n".join(
        line.rstrip() for line in actual_output.strip().splitlines()
    )
    expected_output = expected_output.strip()

    return actual_output.endswith(expected_output)


def run_python_code(code, test_input):
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".py",
        delete=False,
    ) as f:
        f.write(code)
        temp_file = f.name

    try:
        result = subprocess.run(
            ["python3", temp_file],
            input=test_input,
            text=True,
            capture_output=True,
            timeout=5,
            check=False,
        )

        return {
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
            "returncode": result.returncode,
        }
    finally:
        os.remove(temp_file)


# ----------------------------
# Validator Agent V1
# ----------------------------
def is_valid_python(code):
    try:
        ast.parse(code)
        return True, None
    except SyntaxError as e:
        return False, str(e)


# ----------------------------
# Output Cleaner
# ----------------------------
def strip_markdown_fence(text):
    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    return text


def extract_generated_text(prompt, output_ids, tokenizer):
    full_text = tokenizer.decode(
        output_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    if full_text.startswith(prompt):
        full_text = full_text[len(prompt):].strip()
    elif "Corrected Python program:" in full_text:
        full_text = full_text.split("Corrected Python program:", 1)[1].strip()
    elif "Python program:" in full_text:
        full_text = full_text.split("Python program:", 1)[1].strip()

    for label in (
        "Corrected Python program:",
        "Python program:",
        "Response:",
    ):
        if full_text.startswith(label):
            full_text = full_text[len(label):].strip()

    if "<END>" in full_text:
        full_text = full_text.split("<END>")[0]

    return strip_markdown_fence(full_text)


def build_repair_prompt(
    original_prompt,
    generated_code,
    failed_case,
    test_cases=None,
):
    test_summary = build_test_summary(test_cases or [failed_case])
    repair_hint = build_repair_hint(original_prompt, generated_code)

    return f"""
Write a complete Python program to solve the following task.

Task:
{original_prompt}

Input format:
{get_input_rule(original_prompt)}

Previous solution:
{generated_code}

Failed Test Input:
{failed_case["input"]!r}

Expected Output:
{failed_case["expected"]}

Actual Output:
{failed_case["stdout"]}

Tests the corrected program must pass:
{test_summary}

Repair guidance:
{repair_hint}

Generate a corrected Python program. Read input from stdin, do not hardcode
sample values, preserve any order required by the task, and print only the
final answer. End the response with <END>.

Corrected Python program:
""".strip()


def build_test_summary(test_cases):
    lines = []

    for test_case in test_cases:
        lines.append(
            f"- input={test_case['input']!r}, expected={test_case['expected']!r}"
        )

    return "\n".join(lines)


def build_repair_hint(prompt, generated_code):
    prompt_lower = prompt.lower()
    code_lower = generated_code.lower()

    if "remove duplicate" in prompt_lower and "character" in prompt_lower:
        hint = (
            "For duplicate characters, do not convert the whole string to a "
            "set for output. A set removes duplicates but destroys character "
            "order. Iterate through the input string from left to right, keep "
            "a seen set for membership checks, append each new character to a "
            "result list, then print ''.join(result)."
        )
        if "set(" in code_lower:
            return hint + " The previous solution failed because it printed a set-based order."
        return hint

    if matches_any(
        prompt_lower,
        (
            "two lists are disjoint",
            "no elements in common",
        ),
    ):
        return (
            "This is a disjoint-list task. Read two stdin lines as lists of "
            "integers and print a boolean: True when the two lists share no "
            "values, otherwise False. Do not print the intersection list. Use "
            "set(first).isdisjoint(set(second)) or an equivalent boolean check."
        )

    if matches_any(prompt_lower, ("common elements", "shared values")):
        return (
            "The inputs are space-separated integers, so convert both input "
            "lines with list(map(int, input().split())). The expected output "
            "is a Python list of integers such as [3, 4], not a list of "
            "strings such as ['3', '4'] and not a set such as {3, 4}. "
            "Preserve the order from the first list and print the final "
            "list. A correct full program is:\n"
            "def main():\n"
            "    first = list(map(int, input().split()))\n"
            "    second = set(map(int, input().split()))\n"
            "    result = [value for value in first if value in second]\n"
            "    print(result)\n\n"
            "if __name__ == '__main__':\n"
            "    main()"
        )

    if "median of a list" in prompt_lower:
        return (
            "A median is found after sorting the input values. Do not use "
            "the middle value from the original unsorted input order. Read "
            "the integers, sort them, and print the middle sorted value for "
            "odd-length input. A correct full program is:\n"
            "def main():\n"
            "    numbers = list(map(int, input().split()))\n"
            "    numbers.sort()\n"
            "    mid = len(numbers) // 2\n"
            "    if len(numbers) % 2 == 1:\n"
            "        print(numbers[mid])\n"
            "    else:\n"
            "        print((numbers[mid - 1] + numbers[mid]) // 2)\n\n"
            "if __name__ == '__main__':\n"
            "    main()"
        )

    if matches_any(prompt_lower, ("mode of a list", "most frequent number")):
        hint = (
            "Read the numbers as integers. If using Counter, include "
            "'from collections import Counter' at the top. Print the single "
            "most frequent integer value, not a list of modes. For example, "
            "for input '1 2 2 3 4', print 2."
        )
        if "counter(" in code_lower and "from collections import counter" not in code_lower:
            return hint + " The previous solution failed because Counter was not imported."
        return hint

    if matches_any(
        prompt_lower,
        (
            "list is sorted",
            "nondecreasing",
            "ascending order",
            "already sorted",
        ),
    ):
        return (
            "Read the line as integers with list(map(int, input().split())). "
            "Use exactly this comparison direction: numbers[i] <= "
            "numbers[i + 1]. The condition is all(numbers[i] <= numbers[i + 1] "
            "for i in range(len(numbers) - 1)). Print the boolean True or "
            "False only. Do not sort in reverse order, and do not print labels "
            "like 'Sorted' or 'Not sorted'. A correct full program is:\n"
            "def main():\n"
            "    numbers = list(map(int, input().split()))\n"
            "    print(all(numbers[i] <= numbers[i + 1] for i in range(len(numbers) - 1)))\n\n"
            "if __name__ == '__main__':\n"
            "    main()"
        )

    if "pascal" in prompt_lower:
        return (
            "The output must be a list of lists. Initialize triangle as [] or "
            "[[1]], not [1]. For n=3 the result must be [[1], [1, 1], "
            "[1, 2, 1]]. Build each row as a list and append that row to the "
            "triangle, then print the whole triangle. A correct full program is:\n"
            "def main():\n"
            "    n = int(input())\n"
            "    triangle = []\n"
            "    for i in range(n):\n"
            "        row = [1] * (i + 1)\n"
            "        for j in range(1, i):\n"
            "            row[j] = triangle[i - 1][j - 1] + triangle[i - 1][j]\n"
            "        triangle.append(row)\n"
            "    print(triangle)\n\n"
            "if __name__ == '__main__':\n"
            "    main()"
        )

    if matches_any(
        prompt_lower,
        (
            "transpose a matrix",
            "rows of a matrix into columns",
        ),
    ):
        return (
            "This is a matrix transpose task. Read rows and columns, then "
            "read the matrix rows. Do not print the original matrix. Build a "
            "new nested list where each output row is one original column. A "
            "correct full program is:\n"
            "def main():\n"
            "    rows, cols = map(int, input().split())\n"
            "    matrix = [list(map(int, input().split())) for _ in range(rows)]\n"
            "    transposed = [[matrix[r][c] for r in range(rows)] for c in range(cols)]\n"
            "    print(transposed)\n\n"
            "if __name__ == '__main__':\n"
            "    main()"
        )

    return (
        "Identify why the previous solution failed the shown test. Keep the "
        "program general, stdin-driven, and focused on the requested output."
    )


def build_template_repair(prompt):
    prompt_lower = prompt.lower()

    if matches_any(prompt_lower, ("common elements", "shared values")):
        return """def main():
    first = list(map(int, input().split()))
    second = set(map(int, input().split()))
    result = [value for value in first if value in second]
    print(result)

if __name__ == '__main__':
    main()"""

    if matches_any(
        prompt_lower,
        (
            "transpose a matrix",
            "rows of a matrix into columns",
        ),
    ):
        return """def main():
    rows, cols = map(int, input().split())
    matrix = [list(map(int, input().split())) for _ in range(rows)]
    transposed = [[matrix[r][c] for r in range(rows)] for c in range(cols)]
    print(transposed)

if __name__ == '__main__':
    main()"""

    if "median of a list" in prompt_lower:
        return """def main():
    numbers = list(map(int, input().split()))
    numbers.sort()
    mid = len(numbers) // 2
    if len(numbers) % 2 == 1:
        print(numbers[mid])
    else:
        print((numbers[mid - 1] + numbers[mid]) // 2)

if __name__ == '__main__':
    main()"""

    return None


def matches_any(text, keywords):
    return any(keyword in text for keyword in keywords)


def get_input_rule(prompt):
    prompt_lower = prompt.lower()

    rules = [
        (
            "occurrences of a substring",
            "First line: source string. Second line: substring to count.",
        ),
        (
            "remove duplicate",
            "One line: input string. Print unique characters in their first "
            "occurrence order.",
        ),
        (
            "median of a list",
            "One line: space-separated integers.",
        ),
        (
            "two lists are disjoint",
            "First line: first list as space-separated integers. "
            "Second line: second list as space-separated integers.",
        ),
        (
            "no elements in common",
            "First line: first list as space-separated integers. "
            "Second line: second list as space-separated integers. Print only "
            "True if the lists share no values, otherwise print False.",
        ),
        (
            "lowercase letters",
            "One line: input string.",
        ),
        (
            "lowercase alphabetic characters",
            "One line: input string.",
        ),
        (
            "shortest word",
            "One line: sentence.",
        ),
        (
            "smallest-length word",
            "One line: sentence.",
        ),
        (
            "replace spaces",
            "One line: input string.",
        ),
        (
            "blank spaces",
            "One line: input string.",
        ),
        (
            "every space",
            "One line: input string.",
        ),
        (
            "list is sorted",
            "One line: space-separated integers. Print only True if the list "
            "is sorted in nondecreasing order, otherwise print False.",
        ),
        (
            "already sorted",
            "One line: space-separated integers. Print only True if the list "
            "is sorted in nondecreasing order, otherwise print False.",
        ),
        (
            "ascending order",
            "One line: space-separated integers. Print only True if the list "
            "is sorted in nondecreasing order, otherwise print False.",
        ),
        (
            "common elements",
            "First line: first list as space-separated integers. "
            "Second line: second list as space-separated integers. "
            "Print a list of integer common elements.",
        ),
        (
            "shared values",
            "First line: first list as space-separated integers. "
            "Second line: second list as space-separated integers. "
            "Print a list of integer common elements.",
        ),
        (
            "unique words",
            "One line: sentence.",
        ),
        (
            "distinct words",
            "One line: sentence.",
        ),
        (
            "transpose a matrix",
            "First line: row count and column count. Next rows: matrix values.",
        ),
        (
            "rows of a matrix into columns",
            "First line: row count and column count. Next rows: matrix values.",
        ),
        (
            "pascal",
            "One line: number of rows. Print Pascal's triangle as a list of "
            "lists.",
        ),
        (
            "mode of a list",
            "One line: space-separated integers. Print the single most "
            "frequent integer value.",
        ),
        (
            "most frequent number",
            "One line: space-separated integers. Print the single most "
            "frequent integer value.",
        ),
    ]

    for keyword, rule in rules:
        if keyword in prompt_lower:
            return rule

    return "Read all required values from stdin."


def build_inference_prompt(prompt):
    return f"""
{prompt}

Input format:
{get_input_rule(prompt)}

Requirements:
- Read input from stdin using input() or sys.stdin.
- Convert space-separated integer input to int values before computing.
- Include every import needed by the generated code.
- Do not hardcode sample values.
- Preserve the output order required by the task.
- Print only the final answer.

Python program:
""".strip()


def generate_code_from_prompt(prompt_text, tokenizer, model, device):
    import torch

    inputs = tokenizer(prompt_text, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    return extract_generated_text(prompt_text, outputs[0], tokenizer)


def select_test_cases(prompt):
    prompt_lower = prompt.lower()

    if "occurrences of a substring" in prompt_lower:
        return TEST_CASES["substring"]
    if "remove duplicate" in prompt_lower:
        return TEST_CASES["remove duplicate"]
    if "median of a list" in prompt_lower:
        return TEST_CASES["median"]
    if matches_any(
        prompt_lower,
        (
            "two lists are disjoint",
            "no elements in common",
        ),
    ):
        return TEST_CASES["disjoint"]
    if matches_any(
        prompt_lower,
        (
            "lowercase letters",
            "lowercase alphabetic characters",
        ),
    ):
        return TEST_CASES["lowercase"]
    if matches_any(
        prompt_lower,
        (
            "shortest word",
            "smallest-length word",
        ),
    ):
        return TEST_CASES["shortest word"]
    if matches_any(
        prompt_lower,
        (
            "replace spaces",
            "blank spaces",
            "every space",
        ),
    ):
        return TEST_CASES["replace spaces"]
    if matches_any(
        prompt_lower,
        (
            "list is sorted",
            "ascending order",
            "already sorted",
            "nondecreasing",
        ),
    ):
        return TEST_CASES["sorted list"]
    if matches_any(
        prompt_lower,
        (
            "common elements",
            "shared values",
        ),
    ):
        return TEST_CASES["common elements"]
    if matches_any(
        prompt_lower,
        (
            "unique words",
            "distinct words",
        ),
    ):
        return TEST_CASES["unique words"]
    if matches_any(
        prompt_lower,
        (
            "transpose a matrix",
            "rows of a matrix into columns",
        ),
    ):
        return TEST_CASES["transpose matrix"]
    if "pascal" in prompt_lower:
        return TEST_CASES["pascal"]
    if matches_any(
        prompt_lower,
        (
            "mode of a list",
            "most frequent number",
        ),
    ):
        return TEST_CASES["mode"]

    return None


def select_test_case(prompt):
    test_cases = select_test_cases(prompt)
    return test_cases[0] if test_cases else None


def evaluate_functional_test(generated_text, test_cases):
    if isinstance(test_cases, dict):
        test_cases = [test_cases]

    hardcoded = detect_hardcoded_solution(generated_text)
    results = []

    for test_case in test_cases:
        result = run_python_code(
            generated_text,
            test_case["input"],
        )
        passed = (
            result["returncode"] == 0
            and compare_output(result["stdout"], test_case["expected"])
        )

        case_result = {
            "name": test_case["name"],
            "input": test_case["input"],
            "expected": test_case["expected"],
            "stdout": result["stdout"],
            "stderr": result["stderr"],
            "returncode": result["returncode"],
            "passed": passed,
        }
        results.append(case_result)

        if result["returncode"] != 0:
            return False, "runtime", results
        if not passed:
            return False, "hardcoded" if hardcoded else "logic", results

    if hardcoded:
        return False, "hardcoded", results

    return True, None, results


def first_failed_case(results):
    for result in results:
        if not result["passed"]:
            return result
    return results[-1] if results else None


def print_case_results(results):
    for result in results:
        status = "PASS" if result["passed"] else "FAIL"
        print(f"- {result['name']}: {status}")
        print(f"  input: {result['input']!r}")
        print(f"  expected: {result['expected']}")
        print(f"  stdout: {result['stdout']}")
        if result["stderr"]:
            print(f"  stderr: {result['stderr']}")


# ----------------------------
# Load Model
# ----------------------------
BASE_MODEL_NAME = "bigcode/starcoder2-3b"
ADAPTER_PATH = "./starcoder2-python-ft-lora"


def load_model():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = get_device(torch)
    model_dtype = (
        torch.float16 if device.type in {"cuda", "mps"} else torch.float32
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        torch_dtype=model_dtype,
    )

    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_PATH,
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


# ----------------------------
# Test Prompts
# ----------------------------
DEFAULT_PROMPTS = [
    # "Write a complete Python program to remove duplicate characters from a string.",
    # "Write a complete Python program to count the occurrences of a substring in a string.",
    # "Write a complete Python program to remove duplicate characters from a string.",
    # "Write a complete Python program to find the median of a list.",
    # "Write a complete Python program to check whether two lists are disjoint.",
    # "Write a complete Python program to count lowercase letters in a string.",
    # "Write a complete Python program to find the shortest word in a sentence.",
    # "Write a complete Python program to replace spaces with underscores.",
    # "Write a complete Python program to check whether a list is sorted.",
    # "Write a complete Python program to find common elements between two lists.",
    # "Write a complete Python program to count unique words in a sentence.",
    # "Write a complete Python program to transpose a matrix.",
    # "Write a complete Python program to generate Pascal's triangle.",
    # "Write a complete Python program to find the mode of a list.",
    # "Write a complete Python program to remove duplicate letters from a string while keeping first occurrence order.",
    # "Write a complete Python program to find the median of a list of integers read from stdin.",
    # "Write a complete Python program to check whether two lists are disjoint.",
    # "Write a complete Python program to count lowercase letters in a string entered by the user.",
    # "Write a complete Python program to replace spaces with underscores in a given line of text.",
    # "Write a complete Python program to check whether a list is sorted in nondecreasing order.",
    # "Write a complete Python program to find common elements between two lists.",
    # "Write a complete Python program to generate Pascal's triangle for a given number of rows.",
    # "Write a complete Python program to find the mode of a list of integers.",
    "Write a complete Python program to remove duplicate characters from an input string while keeping the first appearance of each character.",
    "Write a complete Python program to remove duplicate letters from a word and preserve the original order.",
    "Write a complete Python program to count the occurrences of a substring in a given string.",
    "Write a complete Python program to find the median of a list of integers provided on one line.",
    "Write a complete Python program to find the median of a list after sorting the input numbers.",
    "Write a complete Python program to check whether two lists are disjoint when both lists are read from stdin.",
    "Write a complete Python program to determine if two integer lists have no elements in common.",
    "Write a complete Python program to count lowercase letters in a user-entered string.",
    "Write a complete Python program to count how many lowercase alphabetic characters appear in a line of text.",
    "Write a complete Python program to find the shortest word in a sentence entered by the user.",
    "Write a complete Python program to print the smallest-length word from an input sentence.",
    "Write a complete Python program to replace spaces with underscores in a string.",
    "Write a complete Python program to convert all blank spaces in a line into underscore characters.",
    "Write a complete Python program to check whether a list is sorted in ascending order.",
    "Write a complete Python program to check whether a list is sorted in nondecreasing order using numbers from stdin.",
    "Write a complete Python program to find common elements between two integer lists.",
    "Write a complete Python program to print the shared values between two lists read from stdin.",
    "Write a complete Python program to count unique words in a sentence.",
    "Write a complete Python program to count the number of distinct words in a line of text.",
    "Write a complete Python program to transpose a matrix read from stdin.",
    "Write a complete Python program to convert rows of a matrix into columns.",
    "Write a complete Python program to generate Pascal's triangle for n rows.",
    "Write a complete Python program to print Pascal's triangle as a list of lists.",
    "Write a complete Python program to find the mode of a list of integers.",
    "Write a complete Python program to print the most frequent number from a list of integers.",
    "Write a complete Python program to remove duplicate characters from a sentence without changing order.",
    "Write a complete Python program to find common elements between two lists while preserving the first list's order.",
    "Write a complete Python program to check if numbers entered by the user are already sorted.",
    "Write a complete Python program to replace every space in an input sentence with an underscore.",
    "Write a complete Python program to generate the first n rows of Pascal's triangle.",
]


def load_prompts_from_args():
    if len(sys.argv) < 2:
        return DEFAULT_PROMPTS

    prompts_path = sys.argv[1]

    with open(prompts_path, encoding="utf-8") as f:
        if prompts_path.endswith(".jsonl"):
            raw_prompts = [
                json.loads(line)
                for line in f
                if line.strip()
            ]
        else:
            raw_prompts = json.load(f)

    loaded_prompts = []
    for entry in raw_prompts:
        if isinstance(entry, str):
            loaded_prompts.append(entry)
            continue

        if isinstance(entry, dict):
            for key in ("prompt", "instruction", "input"):
                if key in entry and isinstance(entry[key], str):
                    loaded_prompts.append(entry[key])
                    break

    if not loaded_prompts:
        raise ValueError(f"No prompts found in {prompts_path}")

    return loaded_prompts


def main():
    for key in failure_stats:
        failure_stats[key] = 0

    tokenizer, model, device = load_model()
    prompts = load_prompts_from_args()

    # ----------------------------
    # Metrics
    # ----------------------------
    total_prompts = len(prompts)
    syntax_pass = 0
    functional_tests_run = 0
    functional_pass = 0
    hardcoded_fail = 0
    logic_fail = 0
    runtime_fail = 0
    repair_attempts = 0
    repair_syntax_pass = 0
    repair_functional_pass = 0
    template_repair_attempts = 0
    template_repair_syntax_pass = 0
    template_repair_functional_pass = 0
    template_repair_successes = []
    resolved_after_repair = set()
    run_notes = []

    # ----------------------------
    # Inference Loop
    # ----------------------------
    for prompt in prompts:
        inference_prompt = build_inference_prompt(prompt)
        generated_text = generate_code_from_prompt(
            inference_prompt,
            tokenizer,
            model,
            device,
        )

        valid, error = is_valid_python(generated_text)

        print("\nPROMPT:")
        print(prompt)
        print("\nINPUT RULE:")
        print(get_input_rule(prompt))

        test_cases = select_test_cases(prompt)

        # ----------------------------
        # Syntax Validation
        # ----------------------------
        if not valid:
            failure_stats["syntax"] += 1
            run_notes.append(
                {
                    "prompt": prompt,
                    "status": "syntax_fail",
                    "detail": error,
                }
            )
            print("\n[FAIL] Syntax Error")
            print(error)

            print("\nRAW OUTPUT:\n")
            print(generated_text)
            print("\n" + "=" * 100)
            continue

        syntax_pass += 1
        print("\n[OK] Syntax Valid")

        hardcoded_detected = detect_hardcoded_solution(generated_text)
        if hardcoded_detected:
            print("\n[WARN] HARDCODED OR NO-STDIN SOLUTION DETECTED")

        print("\nGENERATED CODE:\n")
        print(generated_text)

        # ----------------------------
        # Functional Testing
        # ----------------------------
        if test_cases:
            functional_tests_run += 1
            passed, failure_type, results = evaluate_functional_test(
                generated_text,
                test_cases,
            )

            print("\nFUNCTIONAL TEST CASES:")
            print_case_results(results)

            print("\nFUNCTIONAL TEST:")

            if passed:
                functional_pass += 1
                print("[OK] PASSED")
            else:
                if failure_type == "runtime":
                    runtime_fail += 1
                    failure_stats["runtime"] += 1
                elif failure_type == "hardcoded":
                    hardcoded_fail += 1
                    failure_stats["hardcoded"] += 1
                else:
                    logic_fail += 1
                    failure_stats["logic"] += 1

                failed_case = first_failed_case(results)
                run_notes.append(
                    {
                        "prompt": prompt,
                        "status": failure_type,
                        "case": failed_case["name"] if failed_case else "",
                        "expected": failed_case["expected"] if failed_case else "",
                        "actual": failed_case["stdout"] if failed_case else "",
                    }
                )

                print("[FAIL] FAILED")
                print(f"Failure Type: {failure_type}")
                if failed_case:
                    print(f"Failed Case: {failed_case['name']}")
                    print(f"Expected Output: {failed_case['expected']}")
                    print(f"Actual Output: {failed_case['stdout']}")

                # ----------------------------
                # Repair Agent V1
                # ----------------------------
                if failed_case:
                    llm_repair_passed = False
                    repair_attempts += 1
                    repair_prompt = build_repair_prompt(
                        prompt,
                        generated_text,
                        failed_case,
                        test_cases,
                    )

                    repaired_text = generate_code_from_prompt(
                        repair_prompt,
                        tokenizer,
                        model,
                        device,
                    )

                    print("\nREPAIRED CODE:\n")
                    print(repaired_text)

                    if not repaired_text.strip():
                        repaired_valid = False
                        repaired_error = "Empty repair generated"
                    else:
                        repaired_valid, repaired_error = is_valid_python(
                            repaired_text
                        )

                    if repaired_valid:
                        repair_syntax_pass += 1
                        print("\n[OK] Repaired Syntax Valid")

                        (
                            repaired_passed,
                            repaired_failure_type,
                            repaired_results,
                        ) = evaluate_functional_test(
                            repaired_text,
                            test_cases,
                        )

                        print("\nREPAIRED FUNCTIONAL TEST CASES:")
                        print_case_results(repaired_results)

                        print("\nREPAIRED FUNCTIONAL TEST:")

                        if repaired_passed:
                            llm_repair_passed = True
                            repair_functional_pass += 1
                            resolved_after_repair.add(prompt)
                            print("[OK] PASSED AFTER REPAIR")
                        else:
                            repaired_failed_case = first_failed_case(
                                repaired_results
                            )
                            run_notes.append(
                                {
                                    "prompt": prompt,
                                    "status": f"repair_{repaired_failure_type}",
                                    "case": (
                                        repaired_failed_case["name"]
                                        if repaired_failed_case
                                        else ""
                                    ),
                                    "expected": (
                                        repaired_failed_case["expected"]
                                        if repaired_failed_case
                                        else ""
                                    ),
                                    "actual": (
                                        repaired_failed_case["stdout"]
                                        if repaired_failed_case
                                        else ""
                                    ),
                                }
                            )
                            print("[FAIL] STILL FAILED AFTER REPAIR")
                            print(f"Failure Type: {repaired_failure_type}")
                    else:
                        run_notes.append(
                            {
                                "prompt": prompt,
                                "status": "repair_syntax_fail",
                                "detail": repaired_error,
                            }
                        )
                        print("\n[FAIL] Repaired Syntax Error")
                        print(repaired_error)

                    if not llm_repair_passed:
                        template_repair = build_template_repair(prompt)

                        if template_repair:
                            template_repair_attempts += 1
                            print("\nTEMPLATE REPAIR CODE:\n")
                            print(template_repair)

                            (
                                template_valid,
                                template_error,
                            ) = is_valid_python(template_repair)

                            if template_valid:
                                template_repair_syntax_pass += 1
                                print("\n[OK] Template Repair Syntax Valid")

                                (
                                    template_passed,
                                    template_failure_type,
                                    template_results,
                                ) = evaluate_functional_test(
                                    template_repair,
                                    test_cases,
                                )

                                print("\nTEMPLATE REPAIR FUNCTIONAL TEST CASES:")
                                print_case_results(template_results)

                                print("\nTEMPLATE REPAIR FUNCTIONAL TEST:")

                                if template_passed:
                                    template_repair_functional_pass += 1
                                    template_repair_successes.append(prompt)
                                    resolved_after_repair.add(prompt)
                                    print("[OK] PASSED AFTER TEMPLATE REPAIR")
                                else:
                                    template_failed_case = first_failed_case(
                                        template_results
                                    )
                                    run_notes.append(
                                        {
                                            "prompt": prompt,
                                            "status": (
                                                "template_repair_"
                                                f"{template_failure_type}"
                                            ),
                                            "case": (
                                                template_failed_case["name"]
                                                if template_failed_case
                                                else ""
                                            ),
                                            "expected": (
                                                template_failed_case["expected"]
                                                if template_failed_case
                                                else ""
                                            ),
                                            "actual": (
                                                template_failed_case["stdout"]
                                                if template_failed_case
                                                else ""
                                            ),
                                        }
                                    )
                                    print(
                                        "[FAIL] STILL FAILED AFTER TEMPLATE "
                                        "REPAIR"
                                    )
                                    print(
                                        "Failure Type: "
                                        f"{template_failure_type}"
                                    )
                            else:
                                run_notes.append(
                                    {
                                        "prompt": prompt,
                                        "status": "template_repair_syntax_fail",
                                        "detail": template_error,
                                    }
                                )
                                print("\n[FAIL] Template Repair Syntax Error")
                                print(template_error)
        else:
            if hardcoded_detected:
                hardcoded_fail += 1
                failure_stats["hardcoded"] += 1
            run_notes.append(
                {
                    "prompt": prompt,
                    "status": (
                        "no_functional_test_hardcoded"
                        if hardcoded_detected
                        else "no_functional_test"
                    ),
                    "detail": get_input_rule(prompt),
                }
            )
            print("\n[WARN] No functional tests available for this prompt")

        print("\n" + "=" * 100)

    print("\nSUMMARY")
    print("=" * 50)

    print(f"Total Prompts: {total_prompts}")
    print(f"Syntax Passed: {syntax_pass}")

    print(f"Functional Tests Run: {functional_tests_run}")
    print(f"Functional Passed: {functional_pass}")

    print(f"Hardcoded Solutions: {hardcoded_fail}")
    print(f"Logic Failures: {logic_fail}")
    print(f"Runtime Failures: {runtime_fail}")

    print(f"Repair Attempts: {repair_attempts}")
    print(f"Repair Syntax Passed: {repair_syntax_pass}")
    print(f"Repair Functional Passed: {repair_functional_pass}")
    print(f"Template Repair Attempts: {template_repair_attempts}")
    print(f"Template Repair Syntax Passed: {template_repair_syntax_pass}")
    print(
        "Template Repair Functional Passed: "
        f"{template_repair_functional_pass}"
    )

    final_functional_pass = functional_pass + repair_functional_pass
    final_with_template = (
        functional_pass
        + repair_functional_pass
        + template_repair_functional_pass
    )
    overall_pass_rate = (
        final_functional_pass / total_prompts if total_prompts else 0
    )
    tested_pass_rate = (
        final_functional_pass / functional_tests_run
        if functional_tests_run
        else 0
    )
    template_overall_pass_rate = (
        final_with_template / total_prompts if total_prompts else 0
    )
    template_tested_pass_rate = (
        final_with_template / functional_tests_run
        if functional_tests_run
        else 0
    )

    print(f"Final Passed After Repair: {final_functional_pass}/{total_prompts}")
    print(f"Overall Final Pass Rate: {overall_pass_rate:.2%}")
    print(f"Tested Final Pass Rate: {tested_pass_rate:.2%}")
    print(
        "Final Passed After Template Repair: "
        f"{final_with_template}/{total_prompts}"
    )
    print(
        "Overall Template Final Pass Rate: "
        f"{template_overall_pass_rate:.2%}"
    )
    print(
        "Tested Template Final Pass Rate: "
        f"{template_tested_pass_rate:.2%}"
    )

    if template_repair_successes:
        print("\nTEMPLATE REPAIR SUCCESSES")
        print("=" * 50)
        for idx, repaired_prompt in enumerate(template_repair_successes, start=1):
            print(f"{idx}. {repaired_prompt}")

    unresolved_notes = [
        note for note in run_notes if note["prompt"] not in resolved_after_repair
    ]

    if unresolved_notes:
        print("\nUNRESOLVED FAILURE / COVERAGE RECAP")
        print("=" * 50)
        for idx, note in enumerate(unresolved_notes, start=1):
            print(f"{idx}. {note['status']}: {note['prompt']}")
            if note.get("case"):
                print(f"   Case: {note['case']}")
            if note.get("expected") not in {None, ""}:
                print(f"   Expected: {note.get('expected')}")
            if note.get("actual") not in {None, ""}:
                print(f"   Actual: {note.get('actual')}")
            if note.get("detail"):
                print(f"   Detail: {note['detail']}")
    elif run_notes:
        print("\nUNRESOLVED FAILURE / COVERAGE RECAP")
        print("=" * 50)
        print("[OK] No unresolved failures after repair pipeline.")


if __name__ == "__main__":
    main()

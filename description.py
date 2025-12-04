import json
import pandas as pd
import numpy as np
from openai import OpenAI
from CustomTools.llm import embedding
from tqdm import tqdm


def batched(seq, batch_size):
    for i in range(0, len(seq), batch_size):
        yield seq[i : i + batch_size]


base_instruction = """
You are writing compact English descriptions (~40-60 words each)
focused on the parent company or institution.

Rules:
- Focus on the parent org for each entry.
- If they don't have a parent or they are the main company, just describe them.
- Return one JSON object per line, with fields "id" and "description".
- Use the exact input name as "id".
Examples:
- AWS -> description focused on Amazon.
- FAIR -> description focused on Meta
- Information Sciences Institute, University of Southern California -> description focused on University of Southern California.
"""


def generate_descriptions(
    list_inst,
    batch_size=20,
    output_csv="institution_descriptions.csv",
    save=True,
    verbose=True,
    client=None,
):
    """
    Generate descriptions for the provided institution list using the OpenAI Responses API.

    Returns a tuple: (DataFrame, usage_dict).
    """
    if list_inst is None:
        raise ValueError("list_inst must be a sequence of institution names")

    client = client or OpenAI()

    rows, tot_in, tot_out = [], 0, 0
    num_batches = (len(list_inst) + batch_size - 1) // batch_size if list_inst else 0

    for batch in tqdm(
        batched(list_inst, batch_size),
        total=num_batches,
        desc="Generating descriptions",
        disable=not verbose,
    ):
        names_block = "\n".join(f"- {name}" for name in batch)
        prompt = f"""{base_instruction}

Now write descriptions for these organizations:

{names_block}
"""

        r = client.responses.create(
            model="gpt-5-mini",
            input=prompt,
            temperature=1,
            reasoning={"effort": "low"},
        )

        text = r.output_text.strip()
        # Expecting NDJSON: one JSON object per line, but be robust
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if not line.startswith("{") or not line.endswith("}"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" not in obj or "description" not in obj:
                continue
            rows.append({"id": obj["id"], "description": obj["description"]})

        if getattr(r, "usage", None):
            batch_in = getattr(r.usage, "input_tokens", 0)
            batch_out = getattr(r.usage, "output_tokens", 0)
            tot_in += batch_in
            tot_out += batch_out
            if verbose:
                print(
                    f"[Batch tokens] input: {batch_in}, output: {batch_out}, "
                    f"total: {batch_in + batch_out} | "
                    f"cumulative total: {tot_in + tot_out}"
                )

    df_emb = pd.DataFrame(rows)
    if save and output_csv:
        df_emb.to_csv(output_csv, index=False)
    usage = {
        "input_tokens": tot_in,
        "output_tokens": tot_out,
        "total_tokens": tot_in + tot_out,
    }

    if verbose:
        print(df_emb)
        print(
            "Tokens - input: {0}, output: {1}, total: {2}".format(
                tot_in, tot_out, tot_in + tot_out
            )
        )

    return df_emb, usage

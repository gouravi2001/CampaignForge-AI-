# CampaignForge — AI-assisted Creative Production

CampaignForge turns campaign documents into evidence-linked concepts, submits image-generation workflows to ComfyUI, retrieves generated assets, runs optional advisory visual QA, and supports human approval/rejection.

## What is included

- FastAPI backend and LangGraph campaign workflow.
- PDF/PPTX text extraction and TF-IDF source retrieval with page/slide references.
- Optional OpenAI-compatible LLM brief parsing and concept generation.
- Structured brand rules with deterministic exact-phrase checks and explicit `review` outcomes for checks that require semantic/visual judgment.
- Product/reference image upload.
- Configurable ComfyUI API workflow integration: upload reference image, set mapped node inputs, submit job, check history, retrieve images.
- Generation metadata: prompt, negative prompt, seed, image dimensions, workflow version and model label.
- Optional vision-model QA. Its output is advisory; it never auto-approves an asset.
- Human approve/request-changes actions and a generation history.
- Small browser UI.

## 1. Requirements

- Python 3.11 or newer is recommended.
- ComfyUI running locally or on a reachable machine for image generation.
- An OpenAI-compatible API key is optional. Without it, CampaignForge uses an explicitly labelled demo fallback for brief parsing and concepts. Real ComfyUI generation still requires ComfyUI and a workflow JSON.

## 2. Install and start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`. Start the application from this directory:

```bash
uvicorn app:app --reload
```

Open <http://127.0.0.1:8000>.

## 3. Configure an actual ComfyUI workflow

The included app cannot assume node IDs because every ComfyUI graph can be different.

1. Start with one of the included built-in-node examples, or build/test your own graph in ComfyUI.
   - `comfyui/workflow_txt2img_api.example.json` is a standard SDXL text-to-image graph.
   - `comfyui/workflow_img2img_api.example.json` is a standard SDXL image-to-image graph using a `LoadImage` + `VAEEncode` path.
2. Make sure the checkpoint filename in the workflow (for example `sd_xl_base_1.0.safetensors`) matches a model installed in your ComfyUI `models/checkpoints` folder.
3. To use text-to-image, keep the default `COMFYUI_WORKFLOW_JSON` and node map in `.env`.
4. To use image-to-image, change `COMFYUI_WORKFLOW_JSON` to `./comfyui/workflow_img2img_api.example.json` and replace `COMFYUI_NODE_MAP` with:

   ```dotenv
   COMFYUI_NODE_MAP={"prompt":{"node_id":"6","input":"text"},"negative_prompt":{"node_id":"7","input":"text"},"seed":{"node_id":"3","input":"seed"},"reference_image":{"node_id":"10","input":"image"}}
   ```

   In this sample, the input image determines the latent dimensions and the saved `denoise` value controls how strongly the image can change.
5. For a custom graph, export/download it in **API format** (the API prompt JSON, not only the regular UI workflow file) and set `COMFYUI_WORKFLOW_JSON` to that file.
6. Inspect the node IDs and input names:

   ```bash
   python scripts/inspect_workflow.py comfyui/workflow_api.json
   ```

5. Edit `COMFYUI_NODE_MAP` in `.env` so each CampaignForge input points to the right node and input name.

Example mapping (illustrative only; node IDs are not universal):

```dotenv
COMFYUI_NODE_MAP={"prompt":{"node_id":"6","input":"text"},"negative_prompt":{"node_id":"7","input":"text"},"seed":{"node_id":"3","input":"seed"},"width":{"node_id":"5","input":"width"},"height":{"node_id":"5","input":"height"},"reference_image":{"node_id":"10","input":"image"}}
```

- `prompt` is required.
- Other mappings are optional unless the user supplies a reference image. If a reference image is uploaded/selected, `reference_image` must map to an image-loader node's image input.
- `width`, `height`, and `seed` should only be mapped if your graph exposes those inputs. If not mapped, the graph uses its saved defaults.
- A workflow without reference conditioning can still generate text-to-image assets; leave out the `reference_image` mapping and do not select a reference image.
- If ComfyUI is on another machine/container, change `COMFYUI_URL`. Make sure the app host can reach that address. Do not expose an unauthenticated ComfyUI server publicly.

The integration uses ComfyUI's `/upload/image`, `/prompt`, `/history/{prompt_id}` and `/view` HTTP routes. See the upstream [ComfyUI server routes](https://github.com/Comfy-Org/docs/blob/main/development/comfyui-server/comms_routes.mdx) and [official WebSocket/API example](https://github.com/Comfy-Org/ComfyUI/blob/master/script_examples/websockets_api_example.py).

## 4. Configure LLM and visual QA

Set `OPENAI_API_KEY` and, if needed, `LLM_BASE_URL` / `LLM_MODEL`.

To enable optional image analysis after ComfyUI returns output, set:

```dotenv
VISION_QA_ENABLED=true
VISION_MODEL=gpt-4o-mini
```

Use a model that supports image input at the configured API endpoint. Visual QA can be wrong or incomplete; the UI still requires a human to approve the asset.

## 5. How to use

1. Upload the campaign brief as the first PDF/PPTX file.
2. Add supporting documents after it (brand/product references).
3. Optionally upload product or mood/reference images.
4. Review the extracted summary, retrieved source passages and generated concepts.
5. Edit the image prompt and negative prompt, select a reference image, and submit to ComfyUI.
6. The UI polls ComfyUI history and downloads completed images into `data/media/generated`.
7. Inspect visual QA notes and approve the asset or request changes.

## 6. API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | App/config health |
| GET | `/api/comfyui/status` | Check ComfyUI connectivity |
| POST | `/api/documents/upload` | Upload brief/support docs and reference images |
| GET | `/api/campaigns` | List campaigns |
| GET | `/api/campaigns/{campaign_id}` | Campaign, sources, assets and runs |
| POST | `/api/campaigns/{campaign_id}/generate` | Submit a ComfyUI generation |
| GET | `/api/generations/{run_id}` | Poll status and retrieve outputs |
| POST | `/api/generations/{run_id}/review` | Approve or request changes |
| GET | `/docs` | Swagger/OpenAPI docs |

## 7. Current limitations (be transparent in a demo)

- PDF/PPTX extraction currently reads selectable text and tables. It does not OCR scanned PDFs or automatically extract embedded slide/page images. Upload product/reference images separately.
- Retrieval is TF-IDF keyword ranking, not embedding-based hybrid RAG.
- Brand phrase checks are deterministic and narrow. Requirements needing semantic interpretation are marked for review rather than falsely reported as passed.
- Reference-image generation works only if your ComfyUI workflow has a suitable image input (for example, a Load Image node connected to an image-conditioning path) and that input is mapped.
- The backend checks ComfyUI history when the browser polls. Keep the UI open while a generation is running in this MVP.
- Authentication, multi-user access control, cloud object storage, background job workers, and rate limiting are not included. Do not expose this development MVP directly to the public internet.

## 8. Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

## 9. Suggested interview explanation

"CampaignForge is a human-reviewed creative production pipeline. LangGraph orchestrates brief parsing, evidence retrieval, concept generation and text compliance checks. ComfyUI executes a configurable visual workflow. I persist generation provenance and outputs, then let a human compare, regenerate and approve assets. Automated visual QA is advisory rather than an autonomous approval gate."

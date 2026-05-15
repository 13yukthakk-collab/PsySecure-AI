# PsySecure AI

PsySecure AI is a local Flask web app for multimodal cognitive-security analysis.

It can analyze:

- pasted text
- web links
- uploaded images
- any combination of the above

## Run

```powershell
.\venv\Scripts\activate
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Environment

Create a `.env` file in this folder:

```text
ANTHROPIC_API_KEY=your_api_key_here
```

## Endpoints

`GET /` serves `index.html`.

`POST /analyze` accepts multipart form data:

- `content`: pasted text
- `link`: optional URL
- `image`: optional JPG, PNG, GIF, or WEBP file up to 4 MB

# Browser-style UI test (optional)

This test loads the real web page from a running server (using jsdom, a simulated browser) and checks that the
page lists customers, renders both homepages, re-ranks after a click, hides the static panel and resets the session.

Requirements: Node.js 18 or newer.

```bash
# terminal 1 (from the artefact folder)
uvicorn api.main:app --port 8000

# terminal 2 (from artefact/tests/ui)
npm install jsdom
node ui_test.js            # use BASE_URL=http://localhost:8000/ if the server runs elsewhere
```

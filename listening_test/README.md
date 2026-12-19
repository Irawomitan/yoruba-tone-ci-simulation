# Yoruba tone listening test: remote version

## What's in this folder

- `index.html`: the whole test, including all audio (about 10 MB). Don't edit it.
- `config.js`: your settings. This is the only file you edit.
- `google_apps_script.gs`: code for the Google Sheet that collects answers automatically. It goes into Google Sheets (step 2), **not** onto the website.
- `README.md`: this guide.

## Step 1: Put the test online

**Option A: GitHub + Vercel**
1. Create a new repository on github.com (e.g. `yoruba-tone-test`). It can be private.
2. Click "uploading an existing file" and drag in `index.html` and `config.js`. Commit.
3. On vercel.com, sign in with GitHub, click **Add New → Project**, pick the repository, and click **Deploy**. There's no build step and no settings to change.
4. Vercel gives you a link like `https://yoruba-tone-test.vercel.app`.

Whenever you change `config.js` on GitHub, Vercel updates the site automatically within a minute.

**Option B: Netlify Drop (no account setup)**
Go to app.netlify.com/drop and drag this whole folder onto the page. You get a link immediately.

## Step 2: Collect answers automatically in a Google Sheet (recommended)

1. Create a new Google Sheet (sheets.new). Name it e.g. "Tone test responses".
2. In the sheet: **Extensions → Apps Script**. Delete what's there, paste everything from `google_apps_script.gs`, and click Save.
3. Click **Deploy → New deployment**. Click the gear icon, choose **Web app**. Set:
   - Execute as: **Me**
   - Who has access: **Anyone**
4. Click **Deploy**, approve the permissions (Google warns because it's your own unverified script: click Advanced → Go to project), and copy the **Web app URL** (ends in `/exec`).
5. Paste that URL into `config.js` as `SHEET_URL`, between the quotes. Upload the updated `config.js` (GitHub: open the file, click the pencil icon, paste, commit).

Answers arrive in a tab called `responses`, in batches every 20 answers, at every break, and at the end. Even an unfinished session reaches you.

If you skip this step, volunteers send you their results file at the end using the **Share results file** button (WhatsApp, email, etc.).

Also edit `CONTACT_TEXT` in `config.js` to say where volunteers should send their file, for example: `"Send it on WhatsApp to 080 1234 5678."`

## Step 3: Test it yourself

Open `https://your-link.vercel.app/?p=99`, go through the welcome and headphone check, answer a few, press Pause, refresh the page, and continue. Check that rows appear in your Google Sheet. Participant 99 is a test number and will be excluded from the analysis.

To start over on the same device, finish or use the "Clear them from this device" link on the final screen, or open the link in a different browser.

## Step 4: Send each volunteer a personal link

Give every volunteer their own number in the link:

```
https://your-link.vercel.app/?p=2
https://your-link.vercel.app/?p=3
https://your-link.vercel.app/?p=4
...
```

- Use each number only once. Start at 2 (P01 was your pilot).
- The number decides which conditions each person hears, so keep a list of who got which number.
- Aim for a multiple of 6 completed listeners (12, 18, 24…) for full balance. If someone drops out, give the next new number to a replacement.

## Tips to send volunteers

- Use headphones or earphones (wired or Bluetooth) in a quiet place.
- On iPhone, turn off silent mode.
- They can pause and come back any time, but must use the **same phone/computer and the same browser**, and not private/incognito mode.

## Getting the data

- Google Sheet: **File → Download → Comma-separated values (.csv)**.
- Files shared by volunteers: save them all in one folder.

Analyse the CSV(s) with the scripts in `analysis/`. Occasional duplicate rows can occur if a network connection drops mid-send. The analysis removes duplicates using `session_id` + `block` + `trial`.

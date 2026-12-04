# Fitted: Windows guide

As of 4 Dec 2026.

Every step from the zip file to a live app, written for your Dell Latitude 9420 on Windows with the project in `C:\Users\FG TECH\Desktop\fashion-recommender`. Each command says where to type it.

## What the finished app does

The finished version is a public web page, for example `https://fashionrec-xxxxx-uc.a.run.app`, with two views: the shop (For you, New shopper, Shop by photo, Search), which is what shoppers see, and the team tools (Campaign targeting, Model report), which only your team can open. It works on the real H&M catalogue: 105,000 products with photos and 200,000 customers. Behind it, models retrain themselves once a month and a health check runs every day.

| Who | Task | Where | What they get |
| --- | --- | --- | --- |
| Returning shopper | "Show me what I'd like" | For you tab: pick a customer id (the demo stands in for a login) | 12 products ranked for that customer, each with a reason such as "Bought before", "Matches your style" or "Trending now", plus the customer's recent purchases for comparison |
| New shopper with no history | "I just arrived; I like these three things" | New shopper tab: tap a few products | 12 personal picks right away, computed live from the tapped items, with no purchase history needed |
| Shopper with a photo | "Find me something like this outfit" | Shop by photo tab: upload a photo from the laptop or phone | The closest-looking products in the catalogue, matched by CLIP on the picture itself |
| Shopper who types | "black wool coat" | Search tab | Products whose photos match the words, even when the product name doesn't use them |
| Shopper looking at a product | "What else is like this?" | Click any product card | "You may also like": similar-looking products that are still on sale, leaving out other colours of the same item |
| Marketing or CRM | "Who should get the email about this new jacket?" | Team tools > Campaign targeting: pick a product, including one with no sales yet | The customers most likely to buy it who haven't bought it already, their age mix and club status, and a CSV download of the list |
| Merchandiser | "Which new arrivals will sell, and to whom?" | Team tools > Campaign targeting, new arrivals list | The audience for each new product before it has any sales |
| Product or data team | "Is the model any good? Which ranker wins?" | Model report tab | Offline scores (MAP@12, recall) for every model, the cold-start comparison (text versus image), feature importance, and live click-through rate per ranker from the A/B split |
| ML engineer (you) | Retrain on new data | GitHub > Actions > retrain, or automatic on the 1st of each month | A new model trained on a Kaggle GPU, published with a version number, and the site redeployed |
| Operations (you) | "Is the site up and fast?" | GitHub > Actions > monitor, daily | Response times, a check that recommendations exist, and the A/B table |
| Recruiter or interviewer | "Show me what you built" | The live link, the GitHub README, the Model report tab | A working system plus a results table they can read in two minutes |

Two limits of the finished version:

- Logins and a real shop don't exist. You pick customers from the dataset, and clicks are logged but no one buys anything.
- The data stops in September 2020, so "new arrivals" and "trending" mean as of that date.

## Code check

The code is complete and runs on today's library versions after six fixes, all included in the new zip. I installed the newest release of every library on 23 Nov 2026, ran the whole pipeline, and treated every "deprecated" warning as a failure so nothing breaks in the next release either.

**What I checked**

- Every library has a ready-made Windows package for Python 3.12, 3.13 and 3.14, so nothing needs a compiler on your laptop. I resolved the full list for Windows: 84 packages, none of them NVIDIA-only.
- On Windows, the normal PyTorch package is the CPU version, which is what your laptop needs (it has an Intel graphics chip, not an NVIDIA one).
- I ran the sample end to end from a folder whose path contains a space, like `FG TECH`, using the new Windows commands: make data, train, serve, every API endpoint, photo upload, CSV download.
- I ran the API with only the serving libraries installed (no PyTorch), which is what the cloud container has.
- I exported CLIP to ONNX with the newest open\_clip (4.2.2) and checked that its outputs match PyTorch.

**What I fixed**

| Problem | What would have happened | Fix |
| --- | --- | --- |
| LightGBM's ranker now needs scikit-learn, which wasn't listed | Training stopped with "scikit-learn is required" | Added to the requirements |
| PyTorch 2.15 deprecated the ONNX exporter the code used | Warnings now, failure in a coming release | Switched to the new exporter (one helper, `src/fashionrec/onnx_util.py`) |
| pandas 3.1 deprecated two calls | Warnings now, failure in pandas 4 | Updated both |
| Windows reads text files as cp1252 by default | Possible garbled or failed reads of config and JSON files | Every file is now read and written as UTF-8 |
| Temp files went to `/tmp` | On Windows that becomes `C:\tmp`, which may not exist | Uses the system temp folder |
| No Windows commands (the Makefile needs Linux or macOS) | You'd type long commands and set variables by hand | New `.\fr` commands: `setup`, `sample`, `train`, `serve`, `test`, `python` |

I also updated the GitHub Actions to their current versions, pinned every library to the exact version I tested, closed one file that was left open, and added `CLAUDE.md` so Claude Code on your laptop knows the project and your folder.

**Is it enough to run?** Yes, for everything in this guide. Three things I could not test from here, so the guide tells you what to look for:

- The real CLIP weights download from Hugging Face, which my environment blocks. The code and model name are unchanged and confirmed to exist.
- Kaggle's own PyTorch version is unknown until you run there. The export has a fallback for older versions.
- The Docker image builds in GitHub Actions; my environment has no Docker. The serving libraries it installs were tested directly.

The training scale (200,000 customers, 12 weeks) is set to fit Kaggle's free GPU, and accuracy on real data stays unknown until your first run (Part 7).

## How to read this guide

Every command block starts with a **Where:** line saying which program to type it in. There are only four places:

| Where line | What it means |
| --- | --- |
| **Where: PowerShell, project folder** | A PowerShell window whose prompt ends in `fashion-recommender>` (how to open one is below) |
| **Where: PowerShell, anywhere** | Any PowerShell window; the folder doesn't matter |
| **Where: browser** | A website; the steps say which buttons to click |
| **Where: Notepad** | Editing a file in the project, which the step names |

**Opening PowerShell in the project folder** (you'll do this a lot):

1. Open File Explorer (the yellow folder icon on the taskbar, or press Windows key + E).
2. Go to Desktop, then double-click the `fashion-recommender` folder.
3. Right-click an empty white area inside the folder and choose **Open in Terminal**. On Windows 10, if you don't see that, click the address bar at the top of the window instead, type `powershell` and press Enter.
4. A dark window opens. Check that the last line looks like this:

```
PS C:\Users\FG TECH\Desktop\fashion-recommender>
```

If it shows a different folder, type this and press Enter (keep the quotes, because of the space in `FG TECH`):

```powershell
cd "C:\Users\FG TECH\Desktop\fashion-recommender"
```

**Typing commands**

- Copy a command from this guide, click into the PowerShell window, and paste with Ctrl+V or a right-click. Then press Enter.
- Run one line at a time and wait until the prompt (`PS C:\...>`) comes back before the next one.
- Text in `<ANGLE_BRACKETS>` is a placeholder: replace it, brackets included, with your own value.
- Red text means something failed. Stop there, look the message up in Part 13, or ask Claude Code (next point).
- If you close the window, values you set with `$env:NAME = ...` are forgotten. The steps that need them say so.

**Claude Code on your laptop.** In a PowerShell window in the project folder, type `claude` and press Enter. It reads `CLAUDE.md` in the project, so it already knows your folder and the commands. If a step fails, paste the red error into it and ask what to do. Never paste passwords or keys into it, or into any chat.

**Keep a private notes file for your keys.** Several steps give you a password or key that is shown only once. Save each one in a password manager, or in a text file outside the project such as `C:\Users\FG TECH\Documents\fitted-keys.txt`. Never save them inside `fashion-recommender`, because that folder goes to GitHub.

**Check where your Desktop really is.** On many laptops OneDrive moves the Desktop to `C:\Users\FG TECH\OneDrive\Desktop`. In File Explorer, click the address bar while you're in the Desktop folder to see its real path. If it's under OneDrive, either use that path everywhere this guide says `C:\Users\FG TECH\Desktop`, or (better) put the project in `C:\Users\FG TECH\fashion-recommender` instead, so OneDrive doesn't try to sync the 2 GB of libraries the setup installs.

## Part 1: Prepare the laptop

About 30 minutes, most of it waiting for downloads. You install Python and Git once, unzip the project, and let one command install every library.

### 1.1 Check free disk space

You need about 6 GB free on drive C. Open **Settings** (Windows key + I) > **System** > **Storage** and look at the bar for drive C.

### 1.2 Install Python 3.12

Python.org now installs Python through a small app called the **Python install manager**, which gives you the `py` command.

1. If you installed Python before, remove the old launcher first, because it also uses `py`: **Settings** > **Apps** > **Installed apps**, search "Python Launcher", click the three dots > **Uninstall**. Leave other Python entries alone. If nothing comes up, skip this.
2. Open the **Microsoft Store** app (search "Store" in the Start menu). Search **Python install manager**, check the publisher is **Python Software Foundation**, and click **Get** (or **Install**).
   - No Store on your laptop? Open https://www.python.org/downloads/windows, download the **Python install manager** MSIX file under "Latest Python install manager", and double-click it.
3. Close every PowerShell window you have open, then open a new one (anywhere is fine) so it sees the new `py` command.
4. Install Python 3.12:

**Where: PowerShell, anywhere**

```powershell
py install 3.12
```

The first time, it runs a short setup check and may ask questions, such as whether to add its folder to PATH or enable long paths. Answer `y` (yes) to each one. When it finishes, check it:

**Where: PowerShell, anywhere**

```powershell
py -3.12 --version
```

You should see `Python 3.12.` followed by a number. `py list` shows every Python version you have.

Why 3.12: it's the version the cloud container and GitHub's tests use, so your laptop matches them.

### 1.3 Allow long file paths (recommended)

Some PyTorch files have long paths, and Windows refuses paths over 260 characters unless this is switched on. If you said yes to long paths in 1.2, skip this.

1. Click Start, type `PowerShell`, right-click **Windows PowerShell** and choose **Run as administrator**. Click **Yes**.
2. Paste this, press Enter, then close that window:

**Where: PowerShell as administrator, anywhere**

```powershell
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
```

It prints a few lines ending in `LongPathsEnabled : 1`.

### 1.4 Install Git and the Visual C++ runtime

Git sends your code to GitHub.

1. Open https://git-scm.com/downloads/win and click **Click here to download** (the 64-bit Git for Windows Setup).
2. Run the installer and click **Next** on every screen. The defaults are right.
3. Close PowerShell and open a new one, then check it and tell Git who you are. Use the email address of your GitHub account (or create the account first, Part 3.1, and come back):

**Where: PowerShell, anywhere**

```powershell
git --version
git config --global user.name "<YOUR NAME>"
git config --global user.email "<YOUR GITHUB EMAIL>"
git config --global init.defaultBranch main
```

The first line prints something like `git version 2.5x.x.windows.1`. The other three print nothing, which means they worked.

4. Install Microsoft's **Visual C++ Redistributable**, which LightGBM needs. Without it, `.\fr check` fails with `Could not find module ... lib_lightgbm.dll`. Download https://aka.ms/vs/17/release/vc\_redist.x64.exe, run it and click **Install**. If it says it's already installed, you're done; click **Close**.

### 1.5 Unzip the project

1. Create the folder `fashion-recommender` on your Desktop (right-click the Desktop > **New** > **Folder**) if it isn't there yet.
2. Save `fashion-recommender.zip` from this thread into that folder.
3. Open PowerShell in that folder (see How to read this guide) and run:

**Where: PowerShell, project folder**

```powershell
Expand-Archive -Path .\fashion-recommender.zip -DestinationPath . -Force
Get-ChildItem -Recurse | Unblock-File
dir
```

`dir` should list `README.md`, `fr.cmd`, `CLAUDE.md`, `src`, `docs` and more, directly in this folder. The zip has no folder inside it, so you don't get a second `fashion-recommender` folder inside the first. `Unblock-File` removes Windows' "downloaded from the internet" mark so the scripts run without warnings. You can leave the zip there; Git ignores it.

### 1.6 Install the libraries

**Where: PowerShell, project folder**

```powershell
.\fr setup
```

This takes 10 to 20 minutes and downloads about 1 GB. It installs Python 3.12 if it's missing, creates a private Python folder for this project called `.venv`, and installs the exact library versions I tested into it. Nothing is installed system-wide.

When it's done, the last line says `Setup finished. Next:  .\fr sample`. Then check everything loads:

**Where: PowerShell, project folder**

```powershell
.\fr check
```

You should see the versions (`torch 2.15.0`, `pandas 3.1.1` and so on) and `All libraries import correctly.`

If Windows Security pops up asking about Python and the network, click **Allow**. If setup stops with red text, run `.\fr setup` again; it carries on where it stopped. If it fails the same way twice, see Part 13.

## Part 2: Run the sample app on the laptop

About 15 minutes. This proves your laptop works and shows you the app before you create any account. It uses a made-up sample in the exact H&M format (4,000 customers, 1,091 products with drawn pictures), because the real data is too big for a laptop.

### 2.1 Make the sample data

**Where: PowerShell, project folder**

```powershell
.\fr sample
```

About 10 seconds. It ends with `wrote 1,091 articles, 4,000 customers, 37,066 transactions to data/sample`.

### 2.2 Train every model

**Where: PowerShell, project folder**

```powershell
.\fr train
```

About 3 to 6 minutes on your laptop. It prints a heading for each stage (`=== prepare data ===`, `=== train fold: retrievers ===`, `=== train rankers ===`, `=== evaluate ===` and so on) and finishes with a block of scores, ending in `"metric": "recall@10 among new articles"`. The trained files land in `artifacts\sample`.

The sample uses a small built-in image encoder instead of CLIP, so nothing big is downloaded. Its scores mean nothing, because the data is made up.

### 2.3 Start the app

**Where: PowerShell, project folder**

```powershell
.\fr serve
```

After a few seconds you see `Uvicorn running on http://127.0.0.1:8080`. Leave this window open: the app runs only while it's open. If Windows Security asks about network access, click **Allow**.

Open http://localhost:8080 in Chrome or Edge.

### 2.4 Try each tab

| Tab | Do this | You should see |
| --- | --- | --- |
| For you | Pick any customer from the list | 12 products with a reason under each, and the customer's past purchases |
| New shopper | Tap the heart on 3 or 4 products | 18 picks under Picked for you that follow what you liked |
| Shop by photo | Upload one of the drawn product pictures from `data\work_sample\thumbs` (any `.jpg` inside the numbered folders) | Products on sale that look like it (same colour and shape) |
| Search | Type `red dress` | Mostly red dresses at the top |
| Campaign targeting | Click Team tools at the bottom of the page, pick a new arrival, then download the CSV | A list of customers with scores, an age chart, a CSV file in Downloads |
| Model report | Team tools > Model report, then look | The score tables and the A/B click counts |

**Shop and team views.** The four shop tabs are what shoppers see. Clicking a product there shows its photo, description and "You may also like", with nothing meant for staff. Campaign targeting and Model report sit in the team view: click **Team tools** at the bottom of the page (or open http://localhost:8080/#team), and click **Back to the shop** at the top right to return. On the laptop the team view opens without a key; in the cloud it asks for the team key you create in 8.5, and remembers it until you close the browser tab.

In For you, **How this works** at the bottom lets you preview one ranker for the chosen customer. Previews aren't counted in the A/B test, so the Model report only counts what customers were actually assigned.

The API's own test page is at http://localhost:8080/docs, where you can call each endpoint by hand.

**Stop the app:** click the PowerShell window and press Ctrl+C. If it asks `Terminate batch job (Y/N)?`, type `Y` and press Enter.

### 2.5 Run the tests

**Where: PowerShell, project folder**

```powershell
.\fr test
```

About a minute. It should end with `41 passed`. These are the same tests GitHub runs on every push.

To start the sample again from scratch later: `.\fr clean`, then 2.1 to 2.3.

## Part 3: Put the code on GitHub

About 15 minutes. Kaggle downloads your code from GitHub during training, so the repository must be **public**. It's also your portfolio.

### 3.1 Create the repository

**Where: browser**

1. Sign in at https://github.com (or sign up; use the same email you gave Git in 1.4).
2. Open https://github.com/new.
3. **Repository name:** `fashion-recommender`. **Visibility:** Public.
4. Leave **Add a README**, **.gitignore** and **license** all off; the project has its own.
5. Click **Create repository**. Keep the page open; you need its address, `https://github.com/<YOUR_GITHUB_USERNAME>/fashion-recommender.git`.

### 3.2 Point the training notebook at your repository

**Where: Notepad** (`kaggle\build_notebook.py`)

The zip already points the notebook at `https://github.com/msaadacf/fashion-recommender.git`. If that's your repository, there's nothing to do here: go on to 3.3. Only if your repository has a different name or owner:

1. In File Explorer, open the project folder, then the `kaggle` folder.
2. Right-click `build_notebook.py` > **Open with** > **Notepad**.
3. Press Ctrl+F and search for `REPO_URL`. You'll find this line:

```python
REPO_URL = "https://github.com/msaadacf/fashion-recommender.git"
```

4. Change the address inside the quotes to your repository's address. Save with Ctrl+S and close Notepad.
5. Rebuild the notebook file from it:

**Where: PowerShell, project folder**

```powershell
.\fr notebook
```

It prints `wrote ...\kaggle\fashionrec_train.ipynb`.

### 3.3 Upload the code

Run these one at a time. Replace the placeholder in the fourth line with your username.

**Where: PowerShell, project folder**

```powershell
git init
git add .
git commit -m "Fitted: multimodal fashion recommender"
git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/fashion-recommender.git
git push -u origin main
```

What to expect:

- `git add .` may print warnings like `LF will be replaced by CRLF`. That's normal.
- Before committing, check that no secrets are included: `git status` should not list `.env`, `.venv`, `data` or `artifacts`. The project's `.gitignore` keeps them out.
- On the first `git push`, a **Connect to GitHub** window opens. Click **Sign in with your browser**, then **Authorize** in the browser tab that opens. Git remembers this, so you won't be asked again.
- The push ends with `branch 'main' set up to track 'origin/main'`.

Refresh the repository page in the browser: your files are there.

### 3.4 Watch the first automatic test

**Where: browser**

On the repository page, click the **Actions** tab. A run called **ci** starts by itself and turns green (a check mark) after about 10 minutes. The **deploy**, **retrain** and **monitor** runs skip themselves until you set them up in Parts 9 to 11; a grey skipped mark is expected.

### 3.5 Sending later changes

Whenever you change a file and want it on GitHub:

**Where: PowerShell, project folder**

```powershell
git add .
git commit -m "<what you changed>"
git push
```

Kaggle downloads the code from GitHub at the start of every run, so a code fix reaches Kaggle with a push alone. Only a change to the notebook file itself (`kaggle\fashionrec_train.ipynb`) also needs the import in 7.1 step 2 again.

## Part 4: Kaggle account and data access

About 10 minutes. Kaggle hosts the H&M data and gives you a free GPU to train on.

**Where: browser** for this whole part.

1. Sign up at https://www.kaggle.com (Google sign-in is fine). Note your **username**: it's in the address when you click your profile picture, `kaggle.com/<username>`.
2. **Verify your phone number.** Click your profile picture (top right) > **Settings**, scroll to **Phone verification** and follow the steps. Without this, notebooks get no GPU and no internet, and training fails.
3. **Accept the competition rules.** Open https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations, click the **Data** tab (or **Rules**), and click **I Understand and Accept** (or **Join Competition**). The competition ended in 2022, but you must accept its rules to use the data. If the button is missing and you see the file list, you've already accepted.
4. **Create an API token** (GitHub uses it in Part 11 to start training for you). Profile picture > **Settings** > the **API** section.
   - Newer accounts show **Generate New Token** (or **Create New Token**) that gives you one token string. Copy it into your private notes file as `KAGGLE_API_TOKEN`.
   - If you instead get a downloaded file `kaggle.json` (under **Legacy API Credentials**), open it with Notepad. It contains `"username"` and `"key"`. Copy the key into your notes as `KAGGLE_KEY`, then delete the file from Downloads.
   - Either one is a password. Don't put it in the project folder.

Check: on the competition's **Data** tab you can see files like `articles.csv`, `customers.csv`, `transactions_train.csv` and the `images` folder.

## Part 5: Cloudflare R2 for files

About 20 minutes. R2 stores two things: the model files the app loads when it starts (a private bucket), and the product pictures the browser shows (a public bucket). The free plan covers this project, but Cloudflare asks for a card or PayPal to switch R2 on.

### 5.1 Account and buckets

**Where: browser**

1. Sign up at https://dash.cloudflare.com/sign-up and confirm your email.
2. In the left menu, click **R2 Object Storage** (it may be under **Storage & databases**). Click **Purchase R2 Plan** or **Add R2 subscription** and complete it. The free allowance is 10 GB of storage, 1 million writes and 10 million reads a month, with free downloads.
3. Click **Create bucket**. Name: `fashion-models`. Location: **Automatic**. Click **Create bucket**. Leave it private.
4. Go back to R2 and click **Create bucket** again. Name: `fashion-images`. Click **Create bucket**.
5. Inside `fashion-images`, open **Settings**, find **Public Development URL** (or **r2.dev subdomain**), click **Enable**, type `allow` and confirm.
6. Copy the public address it shows, like `https://pub-1a2b3c4d....r2.dev`, into your notes as `IMAGE_BASE_URL`, with no slash at the end.

The r2.dev address is slowed down under heavy traffic and meant for testing, which is fine for a portfolio demo.

### 5.2 Access key

**Where: browser**

1. On the main R2 page, click **Manage API tokens** (sometimes **API** > **Manage API Tokens**), then **Create API token** (choose the **Account API token** or **User API token** option for R2 if asked).
2. Fill in:
   - **Token name:** `fashionrec`
   - **Permissions:** **Object Read & Write**
   - **Specify bucket(s):** **Apply to specific buckets only**, then pick `fashion-models` and `fashion-images`
   - **TTL:** Forever
3. Click **Create API Token**.
4. The next page shows the values **once**. Copy these three into your notes now:

| Shown as | Save as |
| --- | --- |
| Access Key ID | `R2_ACCESS_KEY_ID` |
| Secret Access Key | `R2_SECRET_ACCESS_KEY` |
| The S3 endpoint, `https://<ACCOUNT_ID>.r2.cloudflarestorage.com` | `R2_ENDPOINT` |

If the endpoint isn't shown, find your **Account ID** on the R2 overview page (right side) and build the address yourself.

### 5.3 Test it from the laptop (optional, 2 minutes)

This uploads the sample pictures into a `test` folder, which proves the keys work. It needs the sample pictures, which .\\fr train makes in Part 2.2; if the folder is missing, the script stops with folder not found. Paste each line after replacing the placeholders, keeping the quotes:

**Where: PowerShell, project folder**

```powershell
$env:R2_ENDPOINT = "https://<ACCOUNT_ID>.r2.cloudflarestorage.com"
$env:R2_ACCESS_KEY_ID = "<ACCESS_KEY_ID>"
$env:R2_SECRET_ACCESS_KEY = "<SECRET_ACCESS_KEY>"
.\fr python scripts\upload_r2.py images --src data\work_sample\thumbs --bucket fashion-images --prefix test
```

It prints `1,091 files, 1,091 to upload ...` and ends with `uploaded 1,091 files in ...s` (the exact count may differ slightly). In the Cloudflare dashboard, `fashion-images` now has a `test` folder; you can delete it (tick it > **Delete**) or leave it, it's about 2 MB.

The three `$env:` values live only in this PowerShell window. Close it when you're done so they don't linger.

## Part 6: Neon Postgres with pgvector

About 15 minutes. Neon is the database: customers, their ready-made top 12, customer vectors for targeting (with a fast vector index), the click log for the A/B test, and a record of each model version.

### 6.1 Create the database

**Where: browser**

1. Sign up at https://neon.tech (GitHub sign-in is fine).
2. Create a project. **Name:** `fitted`. **Postgres version:** the default. **Cloud:** AWS. **Region:** **US East (N. Virginia)** or **US East (Ohio)**, which are close to the Google region used later. Click **Create project**.
3. On the project dashboard, click **Connect**. Turn **Connection pooling** on, choose the **Connection string** view, and click **Show password** then **Copy**. It looks like:

```
postgresql://neondb_owner:<password>@ep-xxxx-pooler.us-east-1.aws.neon.tech/neondb?sslmode=require&channel_binding=require
```

4. Save it in your notes as `DATABASE_URL`. It contains the password.
5. In the left menu, open **SQL Editor**, paste this, and click **Run**:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
SELECT extversion FROM pg_extension WHERE extname = 'vector';
```

The result shows a version number such as `0.8.0`. The project's loader creates every table itself, so that's all the SQL you need.

### 6.2 Test it from the laptop (optional, 5 minutes)

This loads the sample into Neon and runs the app against it. It needs the sample from Part 2. Use single quotes around the address:

**Where: PowerShell, project folder**

```powershell
$env:DATABASE_URL = '<YOUR DATABASE_URL>'
.\fr python scripts\load_postgres.py --artifacts artifacts\sample
```

It prints a line per table (`customers: 4,000 rows ...`, `recs: ...`), then `done. database size now ...`.

In the **same window** (so it still has `DATABASE_URL`), start the app:

**Where: PowerShell, project folder, same window**

```powershell
.\fr serve
```

One of the first log lines says `store=PgStore`, which means the app is reading from Neon. Open http://localhost:8080 and check the For you tab still works, then press Ctrl+C and close the window.

If you get an error mentioning `channel_binding`, remove `&channel_binding=require` from the end of the address and try again.

The real data (Part 7) replaces this sample in Neon. It uses roughly 250 to 350 MB, which fits the free plan; the loader prints the size at the end.

## Part 7: First training run on Kaggle

About 20 minutes of clicking, then 2 to 3 hours of training you don't have to watch. This trains everything on the real H&M data on a free GPU, then uploads the pictures and model to R2 and the customers and recommendations to Neon. Part 3 (GitHub), Part 4 (Kaggle), Part 5 (R2) and Part 6 (Neon) must be done first.

### 7.1 Create the notebook

**Where: browser**

1. Open https://www.kaggle.com/code and click **New Notebook** (or **+ Create** > **New Notebook**).
2. In the notebook's top menu, click **File** > **Import Notebook**. Click **Browse files**, go to `C:\Users\FG TECH\Desktop\fashion-recommender\kaggle`, pick `fashionrec_train.ipynb` and click **Import**. The notebook fills with 8 cells. Make sure it's the version you rebuilt in 3.2. If you made this notebook on an earlier try, open it, click Edit and import the same way: the cells are replaced. Then check the right-hand panel still shows the GPU, Internet On and the H&M input.
3. Rename it: click the title at the top left and type `fashionrec-train`.
4. Turn on the GPU and internet. In the right-hand panel (click the small arrow at the right edge if it's hidden), under **Session options**:
   - **Accelerator:** **GPU T4 x2** (or **GPU P100**). Confirm if asked.
   - **Internet:** **On**.
   - If you don't see these, use the top menu: **Settings** > **Accelerator**, and **Settings** > **Turn on internet**.
5. Attach the data. In the right-hand panel, **Input** > **Add Input**. Search `H&M Personalized Fashion Recommendations`, open the **Competitions** filter if needed, and click the **+** next to it. It then appears under Input.
6. Add your four keys as Kaggle secrets. Top menu **Add-ons** > **Secrets** > **Add Secret**, four times, copying the values from your notes:

| Label | Value |
| --- | --- |
| `R2_ENDPOINT` | from 5.2 |
| `R2_ACCESS_KEY_ID` | from 5.2 |
| `R2_SECRET_ACCESS_KEY` | from 5.2 |
| `DATABASE_URL` | from 6.1 |

Make sure the **Attach to notebook** box is ticked next to each one, then close the Secrets window. Secrets stay in your Kaggle account; they are not saved in the notebook.

7. Click into the second cell and check `REPO_URL` shows your GitHub username, and that PUBLISH = True. The run then publishes to R2 and Neon at the end, using the four secrets. Set it to False only to train without publishing; you then publish by hand with 11.4.

### 7.2 Start the run

**Where: browser**

Click **Save Version** (top right) > choose **Save & Run All (Commit)** > **Save**. This runs the whole notebook on Kaggle's machine even if you close the browser or turn the laptop off.

**The first 3 minutes check everything.** Before any training, the notebook checks that the H&M data is attached, the pictures are there, the GPU is on, all four secrets are attached, Neon accepts your `DATABASE_URL` (so a reset password that didn't make it into the secret shows up here) and the R2 keys can write to both buckets. If anything is off, the run stops there and the version shows **Error**. The log lists each problem after the word `FIX`, with what to do. Fix those and click **Save Version** again. When everything is right, the log shows a column of `ok` lines and `All checks passed`.

Any later step that fails also stops the run right there, with `This step failed` under it. The cause is in the lines just above; look it up in Part 13.

To follow it, click **View Active Events** at the bottom left of any Kaggle page (or open the notebook and its **Versions** list). The log streams there.

| Stage | Roughly |
| --- | --- |
| Download your code, install libraries, check every setting | 3 minutes |
| Prepare data (last 12 weeks, 200,000 sampled customers) | 3 minutes |
| CLIP image and text vectors for 105,000 products, thumbnails | 25 to 40 minutes |
| Train fold: ALS, LightGCN, two-tower | 15 minutes |
| Candidates and 38 features, LightGBM and DeepFM | 10 minutes |
| Test fold: refit, evaluate, cold-start comparison | 25 minutes |
| Final fold: refit on everything, score 200,000 customers, export | 25 minutes |
| Export CLIP to ONNX, upload pictures (about 1.5 GB), load Neon, publish | 15 minutes |

Kaggle gives about 30 GPU hours a week and allows 12 hours per run, so this fits easily.

### 7.3 Check the result

When the version shows **Complete** (green):

1. **Where: browser** (Kaggle). Open the notebook version, scroll to the cell after training: it prints the scores. For this size of system on real H&M data, expect the rankers' MAP@12 around 0.02 to 0.03 and a trending-items baseline lower, around 0.005 to 0.01. Your own numbers are the ones you quote.
2. Still on that page, open the **Output** tab, go into `artifacts`, and download `metrics.json`. Keep it for Part 12.
3. **Where: browser** (Cloudflare). `fashion-images` now has many numbered folders (`010`, `011` ...), and `fashion-models` has a folder like `v20261124-0930` plus a `LATEST` file.
4. **Where: browser** (Neon, SQL Editor). Run:

```sql
SELECT count(*) FROM customers;
SELECT count(*) FROM recs;
```

The first shows about 200,000 and the second about 400,000 (one top 12 per customer for each of the two rankers).

If a step failed, the run stopped at that step. The reason is just above the red error at the bottom of the log; find it in Part 13, fix it and click **Save Version** again. Files already uploaded are skipped. If you set `PUBLISH = False`, the training still produced everything: publish it by hand (Part 11.4).

## Part 8: Google Cloud project, from PowerShell

About 40 minutes. Google Cloud Run hosts the app. Google needs a billing account with a card even though this project stays inside the free allowance; Part 10.4 adds a $1 alert.

### 8.1 Account and billing

**Where: browser**

1. Open https://console.cloud.google.com and sign in with a Google account. Accept the terms.
2. If you're offered the **free trial** ($300 credit for 90 days), click **Start free** / **Activate** and add your card. If not, open the menu (three lines, top left) > **Billing** > **Create account** and add your card.
3. When the trial ends, Google asks you to activate a full account to keep things running. Do it; staying inside the free allowance still costs $0.

### 8.2 Install the Google Cloud CLI

**Where: browser, then the installer**

1. Open https://cloud.google.com/sdk/docs/install, choose **Windows**, and download **Google Cloud CLI installer** (`GoogleCloudSDKInstaller.exe`).
2. Run it. Keep the defaults and click **Next** through each screen. It may also install its own copy of Python; that's fine and separate from the project's.
3. On the last screen, **untick** "Run gcloud init" (you'll sign in with the commands below) and click **Finish**.
4. Close all PowerShell windows and open a new one so it finds `gcloud`.

**Where: PowerShell, anywhere**

```powershell
gcloud --version
```

It lists `Google Cloud SDK` and a version number.

### 8.3 Create the project

Do this whole section in **one** PowerShell window, because later lines use values set in earlier ones. If you close it, re-run the two `$env:` lines before continuing.

Pick a project id: lowercase, globally unique, for example `fitted-recsys-48213` (any 5 digits).

**Where: PowerShell, anywhere (keep this window open until 8.6)**

```powershell
gcloud auth login
$env:PROJECT_ID = "fitted-recsys-<5 DIGITS>"
$env:REGION = "us-central1"
gcloud projects create $env:PROJECT_ID --name="Fitted"
gcloud config set project $env:PROJECT_ID
gcloud billing accounts list
```

- `gcloud auth login` opens your browser. Pick your Google account and click **Allow**. PowerShell then says `You are now logged in as ...`.
- If `projects create` says the id is taken, change the digits and run that line and the next again.
- `billing accounts list` prints a table. Copy the **ACCOUNT\_ID** (like `01AB23-C4D5E6-F7G8H9`), then:

**Where: PowerShell, same window**

```powershell
gcloud billing projects link $env:PROJECT_ID --billing-account=<ACCOUNT_ID>
gcloud services enable run.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com iam.googleapis.com cloudresourcemanager.googleapis.com compute.googleapis.com
```

The second line takes a minute or two and ends with `finished successfully`. The project id is the fitted-recsys-... name you typed on the $env:PROJECT\_ID line, not the long operations/... text that may print. Check it with gcloud config get-value project, and write it in your notes as `GCP_PROJECT_ID`.

`us-central1` is one of the regions where Cloud Run's free allowance applies.

### 8.4 A place to store the app's container image

**Where: PowerShell, same window**

```powershell
gcloud artifacts repositories create fashionrec --repository-format=docker --location=$env:REGION --description="Fitted API images"
```

It ends with `Created repository [fashionrec]`.

### 8.5 Store the four secrets

The app reads the database address and R2 keys from Google's Secret Manager, so they never sit in code. Use the website for this, because PowerShell can add hidden characters when piping text.

**Where: browser**

1. Open https://console.cloud.google.com/security/secret-manager. Check your project `fitted-recsys-...` is selected in the project picker at the top.
2. Click **Create secret**. **Name:** `DATABASE_URL`. **Secret value:** paste the Neon address from your notes. Click **Create secret**.
3. Repeat for `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY`. Names must match exactly, in capitals.
4. Make a team key, the password that opens the team tools (campaign targeting with customer lists, and the model report). In PowerShell run `[guid]::NewGuid().ToString("N")`, which prints 32 letters and digits. Save them in your notes as `TEAM_KEY`, then create one more secret here named `TEAM_KEY` with that value. Without this secret the deploy in Part 10 stops with `Secret ... TEAM_KEY ... not found`.

Now let the app read them:

**Where: PowerShell, same window**

```powershell
$PROJECT_NUMBER = gcloud projects describe $env:PROJECT_ID --format="value(projectNumber)"
gcloud projects add-iam-policy-binding $env:PROJECT_ID --member="serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" --role="roles/secretmanager.secretAccessor"
```

It prints the project's policy, ending with `version: 1`.

### 8.6 A key for GitHub to deploy with

GitHub Actions needs its own identity to push the app to Cloud Run.

**Where: PowerShell, same window**

```powershell
gcloud iam service-accounts create github-deployer --display-name="GitHub deployer"
$SA = "github-deployer@$($env:PROJECT_ID).iam.gserviceaccount.com"
foreach ($ROLE in "roles/run.admin", "roles/artifactregistry.repoAdmin", "roles/iam.serviceAccountUser") { gcloud projects add-iam-policy-binding $env:PROJECT_ID --member="serviceAccount:$SA" --role=$ROLE }
gcloud iam service-accounts keys create "$HOME\github-deployer-key.json" --iam-account=$SA
```

The last line ends with `created key [...] ... [C:\Users\FG TECH\github-deployer-key.json]`. That file is a password. It's in your user folder, outside the project, so it can't reach GitHub by accident. You paste it into GitHub in Part 9 and then delete it.

If the last line fails with `Key creation is not allowed on this service account`, your Google account belongs to an organization that blocks keys. Personal Gmail accounts don't have this. See Part 13.

## Part 9: GitHub secrets and variables

About 15 minutes. GitHub Actions needs your keys to deploy, retrain and monitor. Secrets are hidden after you save them; variables stay readable.

**Where: browser.** Open your repository on GitHub, then **Settings** (top tab) > in the left menu **Secrets and variables** > **Actions**.

### 9.1 Secrets

On the **Secrets** tab, click **New repository secret** once per row. Type the **Name** exactly as shown, paste the value, click **Add secret**.

| Name | Value |
| --- | --- |
| `GCP_SA_KEY` | The whole Google key file (see below) |
| `DATABASE_URL` | Neon address, from 6.1 |
| `R2_ACCESS_KEY_ID` | from 5.2 |
| `R2_SECRET_ACCESS_KEY` | from 5.2 |
| `TEAM_KEY` | your team key, from 8.5 (the daily check uses it to read the A/B table) |
| `KAGGLE_USERNAME` | your Kaggle username, from Part 4 |
| `KAGGLE_API_TOKEN` | the Kaggle token, if you got a single token in Part 4 |
| `KAGGLE_KEY` | the `key` from `kaggle.json`, only if you got the file instead |

To copy the Google key file:

**Where: PowerShell, anywhere**

```powershell
notepad "$HOME\github-deployer-key.json"
```

In Notepad press Ctrl+A, then Ctrl+C, and paste into the `GCP_SA_KEY` value box. Close Notepad without changing anything.

### 9.2 Variables

Click the **Variables** tab, then **New repository variable** once per row:

| Name | Value |
| --- | --- |
| `GCP_PROJECT_ID` | your project id from 8.3, like `fitted-recsys-48213` |
| `GCP_REGION` | `us-central1` |
| `ARTIFACTS_URI` | `s3://fashion-models/LATEST` |
| `IMAGE_BASE_URL` | your r2.dev address from 5.1, no slash at the end |
| `R2_ENDPOINT` | `https://<ACCOUNT_ID>.r2.cloudflarestorage.com` from 5.2 |

Two more come later: `APP_URL` in 10.3, and `ENABLE_RETRAIN` in 11.2 if you want monthly retraining.

### 9.3 Delete the key file

GitHub has it now, so remove the copy on your laptop:

**Where: PowerShell, anywhere**

```powershell
Remove-Item "$HOME\github-deployer-key.json"
```

It prints nothing. Running `dir "$HOME\github-deployer-key.json"` afterwards says it cannot find the file, which is what you want.

## Part 10: First deploy to Cloud Run

About 20 minutes. Part 7 (training) must have finished, because the app loads the model it published.

### 10.1 Run the deploy

**Where: browser** (GitHub)

1. In your repository, click **Actions**, then **deploy** in the left list.
2. Click **Run workflow** (right side) > keep branch `main` > the green **Run workflow** button.
3. Click the new run to watch it. It first checks the model you published in Part 7: that it is in R2, has every file, and fits in the app's memory. If anything is off, it stops within a minute with a message that says what to do (Part 13, Cloud). Then it builds the app's container, uploads it to Google, deploys it to Cloud Run and checks it answers. That takes 5 to 8 minutes.
4. When it's green, the run's summary page ends with **Live at https://fashionrec-xxxxxxxx-uc.a.run.app**. Copy that address.

From now on, every push to `main` that passes the tests redeploys by itself.

### 10.2 Open the app

**Where: browser**

Open the address. The first visit after the app has been idle takes 20 to 40 seconds, because Cloud Run starts it from zero and it downloads about 1 GB of model files from R2. After that, pages respond in well under a second. That pause is the price of paying nothing while nobody is using it.

Check: try each tab as in 2.4, this time with real products: upload a photo of clothes from your phone in **Shop by photo**, search `black wool coat`, and in **Campaign targeting** pick a new arrival and download the CSV. To reach Campaign targeting, click Team tools at the bottom of the page and enter your team key from 8.5. The line at the bottom of the team view should show about 105,000 articles, 200,000 customers and CLIP.

### 10.3 Save the address for the daily check

**Where: browser** (GitHub)

**Settings** > **Secrets and variables** > **Actions** > **Variables** > **New repository variable**. **Name:** `APP_URL`. **Value:** the address from 10.1, with no slash at the end. **Add variable**.

### 10.4 Budget alert (don't skip)

**Where: browser** (Google Cloud)

1. Open https://console.cloud.google.com/billing and pick your billing account.
2. In the left menu, **Budgets & alerts** > **Create budget**.
3. **Name:** `fitted`. **Projects:** your project. Click **Next**.
4. **Budget type:** Specified amount. **Target amount:** `1` (dollar). Click **Next**.
5. Keep the alert thresholds at 50%, 90% and 100%, with email alerts to billing admins. Click **Finish**.

A budget only emails you; it doesn't stop spending. The project's settings (scale to zero, at most 2 copies running, old images deleted) keep it inside the free allowance for portfolio traffic.

## Part 11: Retraining, monitoring and publishing by hand

### 11.1 What runs by itself

| Workflow | When | What it does |
| --- | --- | --- |
| `ci` | Every push | Lint, the end-to-end test on sample data, a Docker build |
| `deploy` | After `ci` passes on `main`, after `retrain`, or by hand | Build, upload, deploy, check it answers, delete old images |
| `retrain` | By hand, or 04:00 UTC on the 1st of each month once switched on | Sends the notebook to Kaggle's GPU, waits, publishes the new model, redeploys |
| `monitor` | Daily, once `APP_URL` is set | Calls the live app, checks speed and that recommendations exist, prints the A/B table |

### 11.2 Try a retrain by hand once

**Where: browser** (GitHub)

**Actions** > **retrain** > **Run workflow** > **Run workflow**. It creates or updates a private Kaggle notebook called `fashionrec-train` under your account and runs it on a GPU. The GitHub job waits up to about 5.5 hours, then `deploy` runs and Cloud Run loads the new model.

To make it monthly, add the repository variable `ENABLE_RETRAIN` with value `true` (same place as 10.3).

The H&M data ends in September 2020, so a monthly retrain re-runs the same data. The point is to show the production pattern: a scheduled, versioned model that publishes itself. To save GPU hours, leave `ENABLE_RETRAIN` unset and run it by hand when you want.

### 11.3 Where to look when something seems off

- App logs: https://console.cloud.google.com/run > `fashionrec` > **Logs**. Every request is logged with its time.
- Model versions, in Neon's SQL Editor: `SELECT id, created_at, metrics->'rankers' FROM model_runs ORDER BY id DESC;`
- A/B test: the app's **Model report** tab, or in Neon `SELECT model, event, count(*) FROM events GROUP BY 1, 2;`
- Daily check results: GitHub **Actions** > **monitor** > the latest run.

### 11.4 Publishing a model by hand

Use this if the Kaggle run trained fine but couldn't publish (for example, secrets weren't attached).

1. **Where: browser** (Kaggle). Open the finished notebook version > **Output** tab > download the `artifacts` folder (the download button next to it gives a zip).
2. **Where: File Explorer.** In Downloads, right-click the zip > **Extract All** > **Extract**. Note the folder path, for example `C:\Users\FG TECH\Downloads\artifacts`. Open it and check it contains `manifest.json`; if there's another `artifacts` folder inside, use that one.
3. Load Neon and R2. Replace the placeholders, keep the quotes:

**Where: PowerShell, project folder**

```powershell
$env:DATABASE_URL = '<YOUR DATABASE_URL>'
$env:R2_ENDPOINT = "https://<ACCOUNT_ID>.r2.cloudflarestorage.com"
$env:R2_ACCESS_KEY_ID = "<ACCESS_KEY_ID>"
$env:R2_SECRET_ACCESS_KEY = "<SECRET_ACCESS_KEY>"
.\fr python scripts\load_postgres.py --artifacts "C:\Users\FG TECH\Downloads\artifacts"
.\fr python scripts\upload_r2.py publish --src "C:\Users\FG TECH\Downloads\artifacts" --bucket fashion-models --version v-manual-1
```

The last line ends with `LATEST -> v-manual-1`. It keeps the 3 newest model versions in R2 and deletes older ones. Use a new version name each time (`v-manual-2` and so on).

4. **Where: browser** (GitHub). **Actions** > **deploy** > **Run workflow**, so Cloud Run starts fresh and loads the new version.

Close the PowerShell window afterwards so the keys don't stay in it.

## Part 12: Fill in your results and keep it free

### 12.1 Put your real numbers in the README

1. **Where: File Explorer.** Copy `metrics.json` (from 7.3) into the project folder, or open it from Downloads.
2. **Where: Notepad.** Open `metrics.json`. The numbers you need are under `"rankers"` and `"retrievers"` (each model's `"map@12"` and `"recall@12"`) and under `"cold_start"`. The live app's **Model report** tab shows the same numbers in tables, which is easier to read.
3. **Where: Notepad.** Open `README.md` from the project folder. In the **Results** table, replace each `_run_` with the matching number, rounded to 4 decimals. Fill the cold-start line the same way. Save.
4. Take a screenshot of each app tab (Windows key + Shift + S, drag over the page, then paste into Paint and save as PNG). Save them in `docs\screenshots`, replacing the `sample-*.png` files with the same names, or update the names in `README.md`.
5. Send it to GitHub:

**Where: PowerShell, project folder**

```powershell
git add .
git commit -m "Add real results and screenshots"
git push
```

6. **Where: browser** (GitHub). On the repository page, click the gear next to **About** (right side), paste the app address into **Website**, and save. Then on your profile page, **Customize your pins** and pin `fashion-recommender`. Put the live link on your CV.

### 12.2 Keeping it free

| Service | Free allowance (checked Oct 2026) | This project uses |
| --- | --- | --- |
| Cloud Run | 180,000 vCPU-seconds, 360,000 GiB-seconds, 2 million requests a month | 1 vCPU and 2 GiB, billed only while answering requests: about 50 busy hours a month are free |
| Artifact Registry | 0.5 GB | About 210 MB per image; deploy keeps only the 2 newest |
| Secret Manager | 6 active secret versions | 3 |
| Neon | 0.5 GB or more per project (check https://neon.com/docs/introduction/plans) | About 300 MB |
| Cloudflare R2 | 10 GB, 1 million writes, 10 million reads a month, free downloads | About 1.5 GB of pictures plus about 1 GB per model version, 3 versions kept |
| Kaggle | About 30 GPU hours a week | About 3 hours per run |
| GitHub Actions | Unlimited for public repositories |  |

What would cost money, and what the project already does about it:

- Keeping a copy always running (`--min-instances` above 0) is billed even when idle. It's set to 0.
- A traffic spike starting many copies. It's capped at 2.
- Old images and model versions piling up. Both are deleted automatically.

The trade-off to mention in interviews: scaling to zero means a 20 to 40 second first load. A paid setup would keep one copy warm for roughly $10 to $15 a month.

## Part 13: Troubleshooting

Find the message you see in the left column. If it isn't here, open Claude Code in the project folder (`claude`), paste the red text, and ask.

### On the laptop

| You see | Fix |
| --- | --- |
| `.\fr : The term '.\fr' is not recognized` | You're not in the project folder. Check the prompt ends in `fashion-recommender>`, or run the `cd "C:\Users\FG TECH\Desktop\fashion-recommender"` line from How to read this guide |
| `py : The term 'py' is not recognized` | The Python install manager isn't installed, or this window was open before you installed it. Do 1.2, then open a new PowerShell window |
| Could not find module ...lib\_lightgbm.dll (or one of its dependencies) | Install the Visual C++ Redistributable (1.4 step 4), close and reopen PowerShell, then .\\fr check. No need to run setup again |
| psycopg.ProgrammingError: invalid connection option "postgresql://..." | A space or line break slipped in front of the address when you pasted it. Type the line again so the quote is followed directly by postgresql:// (zips from 1 Dec 2026 ignore the stray space for you). |
| no trained model in ...artifacts\\sample | Run .\\fr sample and then .\\fr train (Part 2) first; they create artifacts\\sample. |
| The 'install' command is unavailable because this is the legacy py.exe command | An older Python left its old launcher behind. Easiest: download the latest zip, unzip it over the folder (1.5), and run .\\fr setup; it uses the Python 3.13 you already have. Or uninstall Python Launcher in Settings > Apps > Installed apps, install the Python install manager (1.2), open a new PowerShell window and run .\\fr setup |
| `No suitable Python runtime found` or setup can't find 3.12 | Run `py install 3.12` yourself and answer its questions, then `.\fr setup` again |
| `running scripts is disabled on this system` | You ran a `.ps1` file directly. Use the `.\fr ...` commands, which don't need that setting |
| `OSError` mentioning a long path, or a file path that's cut off, during setup | Do 1.3 (long paths), restart the laptop, then `.\fr setup` |
| Setup stops with a network, SSL or timeout error | Check the internet connection and run `.\fr setup` again; it carries on. On an office or university network, try a home network |
| `.\fr check` shows Python 3.13 or 3.14 instead of 3.12 | Run `Remove-Item -Recurse -Force .venv`, then `.\fr setup` |
| `ModuleNotFoundError: No module named 'fashionrec'` | Run `.\fr setup` again (it registers the project with Python) |
| `[WinError 10048]` or "address already in use" when serving | Another copy of the app is running. Find its PowerShell window and press Ctrl+C, or restart the laptop |
| `PermissionError: [WinError 32]` (file in use) during `.\fr clean` or train | Stop the app (Ctrl+C) and close Excel or any program that has a project file open, then retry |
| `No trained sample yet` | Run `.\fr sample`, then `.\fr train` |
| Everything is very slow, or OneDrive shows thousands of files syncing | The project is inside OneDrive. Move the folder out (see How to read this guide), then delete `.venv` and run `.\fr setup` |
| `git push` asks for a password and rejects it | GitHub doesn't accept passwords. Run `git push` again and choose **Sign in with your browser** |
| `gcloud : The term 'gcloud' is not recognized` | Open a new PowerShell window after installing (8.2) |
| A command using `$env:PROJECT_ID` says the project id is empty | You're in a new window. Re-run the `$env:PROJECT_ID = ...` and `$env:REGION = ...` lines |

### Kaggle

| You see | Fix |
| --- | --- |
| `FileNotFoundError` for `/kaggle/input/h-and-m-personalized-fashion-recommendations/transactions_train.csv` | Kaggle moved competition data to `/kaggle/input/competitions/`. Zips from 1 Dec 2026 find the data wherever it is: unzip the latest over the folder (1.5), push (3.5), import the notebook again (7.1 step 2) and run again |
| `FIX  The H&M competition data is not attached` | Accept the competition rules (Part 4 step 3) and add the competition as Input (7.1 step 5). The message also lists what is attached |
| `FIX  No GPU` | Verify your phone (Part 4 step 2), then set Accelerator to a GPU (7.1 step 4) |
| `Could not download the code from GitHub` | Set Internet to On (7.1 step 4). The repository must be public and `REPO_URL` must have your username (3.2) |
| `FIX  Kaggle secret(s) not attached` | **Add-ons** > **Secrets**: add the ones it names and tick each one's box for this notebook (7.1 step 6). Or set `PUBLISH = False` and publish by hand (11.4) |
| `FIX  Can't connect to Neon` with `password authentication failed` | The secret holds an old password. In Neon, click **Connect**, copy the address again, and paste it as the new value of the `DATABASE_URL` secret (**Add-ons** > **Secrets**, the pencil next to it) |
| `FIX  R2 bucket ...` with `NoSuchBucket`, `AccessDenied` or `SignatureDoesNotMatch` | The message says which: a bucket name doesn't match 5.1, the token lacks Object Read & Write on both buckets, or a key was mistyped (5.2) |
| `This step failed (exit code 1)` | The real error is in the lines just above it. Look for it in this table |
| `ERROR: pip's dependency resolver does not currently take into account ...` while installing | Normal. It's about Kaggle's own packages, which this project doesn't use; the run carries on |
| CUDA out of memory | In `configs\full.yaml` (Notepad), set `two_tower` `batch_size: 1024` and `lightgcn` `batch_size: 8192`, push to GitHub (3.5), run again |
| Out of RAM in "prod: score and export" | In `configs\full.yaml`, set `serve_customers: 100000`, push, run again |
| The run takes too long | In `configs\full.yaml`, set `data` `max_customers: 100000` and add the line `   ablation: [none, both] ` (two spaces first) under `two_tower:`, push, run again |
| An error in the CLIP ONNX export | Copy the last 30 lines of the log and ask Claude Code; Kaggle's PyTorch version may differ from the one I tested |

### Cloud

| You see | Fix |
| --- | --- |
| Neon: `channel binding` or SSL error | Remove `&channel_binding=require` from the address, in your notes, the GitHub secret and the Google secret |
| Deploy: `Permission denied` on `run.services.setIamPolicy` | The deployer is missing a role; re-run the `foreach` line in 8.6 |
| Deploy: `secret ... not found` or `Permission denied on secret` | The three secret names must match exactly (8.5), and the access line in 8.5 must have run |
| Deploy: `default compute service account ... does not exist` | Run `gcloud services enable compute.googleapis.com` (8.3), wait two minutes, re-run 8.5's access line and the deploy |
| `Key creation is not allowed on this service account` | Your Google account is in an organization that blocks keys. Use a personal Gmail account for this project, or ask its admin to allow keys for this project |
| App shows "internal error" right after deploy | Look at the Cloud Run logs (11.3). Usually a wrong `ARTIFACTS_URI`, R2 address or key, or no `LATEST` file yet in `fashion-models` (it appears after the first training run) |
| Deploy: The user-provided container failed to start and listen on the port defined provided by the PORT=8080 environment variable | Open the Logs URL printed in that step; the last red lines say why. Memory limit of 2048 MiB exceeded was a bug in zips before 2 Dec 2026: unzip the newest zip over your folder (1.5), run .\\fr test, then send it with 3.5. The deploy runs again by itself. If the newest zip still says that, raise the memory as in the too close row below. |
| Deploy stops at Check the published model: No published model at s3://fashion-models/LATEST | Training hasn't published a model yet. Finish the Kaggle run with PUBLISH = True (Part 7), or publish by hand (11.4), then run the deploy workflow again. |
| Deploy stops at Check the published model: The model ... is incomplete; missing ... | Publishing stopped part way. Publish again (Part 7 or 11.4), then run the deploy workflow again. |
| Deploy stops at Check the published model: ... too close to Cloud Run's 2048 MB | At the top of .github\\workflows\\deploy.yml (Notepad), change MEMORY: 2Gi to MEMORY: 4Gi and MEMORY\_MB: 2048 to MEMORY\_MB: 4096, then send it with 3.5. 4 GB uses up Cloud Run's free monthly allowance twice as fast. |
| Deploy stops at Check the published model: Not set in GitHub, No R2 bucket, or Couldn't read the model from R2 | The message names what to fix: the ARTIFACTS\_URI or R2\_ENDPOINT variable (9.2), or the R2\_ACCESS\_KEY\_ID or R2\_SECRET\_ACCESS\_KEY secret (9.1). |
| Deploy: Keep only the 2 newest images fails with manifest is referenced by parent manifests | The app is live already; only the cleanup failed. It was a bug in zips before 2 Dec 2026 (evening): unzip the newest zip over your folder (1.5) and send it with 3.5. The next deploy cleans up the old images by itself. |
| Deploy stops at Check the live app with Photo search failed, Text search failed or runs the dev encoder | The app is up but a search doesn't work. The Reason part of the message says why; paste the red lines to Claude Code. runs the dev encoder means the CLIP files couldn't be read from R2: publish again (11.4) and run deploy again. |
| Deploy stops at Check the live app with None of the product pictures are in the fashion-images bucket | The pictures were never uploaded. Run the Kaggle notebook again with PUBLISH = True (it uploads only what's missing), then run deploy again. |
| Yellow warning in Check the live app: GitHub's machine couldn't download ... (HTTP 403) | Nothing to fix. Cloudflare's free r2.dev address refuses downloads from data centres like GitHub's but serves browsers. Open the address it names in your browser; if the picture shows, all is well. |
| Where is the full log of a deploy run? | On the run's page, click the deploy box (or deploy in the left list). Each step opens with a click; the failing one is marked with a red cross and opens by itself. |
| Nothing can be typed into the search box or the team key box | A bug in zips before 3 Dec 2026. Unzip the newest zip over your folder (1.5) and send it with 3.5. |
| Product pictures are broken | `IMAGE_BASE_URL` must be the r2.dev address with no slash at the end, and the bucket's public address must be enabled (5.1) |
| `retrain` stops waiting after about 5.5 hours | The Kaggle run is still going. Let it finish, then publish by hand (11.4) |
| `retrain`: `kaggle kernels push` 401 or 403 | Check the `KAGGLE_USERNAME` and `KAGGLE_API_TOKEN` (or `KAGGLE_KEY`) secrets (9.1) |
| Deploy stops with Secret ... TEAM\_KEY ... not found | Create the TEAM\_KEY secret in Google Secret Manager (8.5, step 4), then run the deploy workflow again. |
| Team tools says That key didn't work | Type the key exactly as saved in the TEAM\_KEY secret. If you changed the secret, run the deploy workflow again so the app picks up the new value. |
| GitHub ci fails with No module named 'fashionrec.data' or operator torchvision::nms does not exist | Both were bugs in zips before 1 Dec 2026. Unzip the newest zip over your folder (1.5), run .\\fr setup and .\\fr test, then send it with 3.5. The ci run turns green. |

## Part 14: Talking about it in interviews

The job you're aiming for asks about recommendation and ranking systems, neural networks, graphs, DeepFM and matrix factorization. This is the order an interviewer usually goes in.

1. **The problem.** From two years of H&M purchases, predict the 12 products each customer buys next week, scored by MAP@12 on a week no model has seen. Also recommend new products with no sales (cold start), and pick which customers marketing should target for a product.
2. **Why two stages.** Scoring 105,000 products per customer with a heavy model is too slow. Cheap retrievers each propose about 40 candidates (for recall), and a ranker with 38 features orders the roughly 120 merged ones (for precision). Quote your candidate recall: it's the ceiling for the ranker.
3. **Matrix factorization (ALS).** Purchases become confidence weights with time decay, and alternating least squares solves customer and product factors in closed form (Hu, Koren and Volinsky, 2008). Fast and strong, but it can't score products with no purchases.
4. **Graph (LightGCN).** Customers and products form a two-sided graph. LightGCN averages neighbours' embeddings over 3 layers, with no extra weights, so taste spreads from customer to product to similar customers. Trained with BPR loss. Compare it to ALS in your results.
5. **Deep learning and multimodal (two-tower).** The product tower reads CLIP image and text vectors plus attributes; the customer tower reads their recent products plus demographics. In-batch softmax with logQ correction for popularity. Because products are described by content, a new one gets a vector on day one. Your cold-start table is the evidence for whether images help.
6. **DeepFM against LightGBM.** Same 38 features. DeepFM is a factorization machine (every pair of features interacts through shared embeddings) plus a neural network, written by hand in PyTorch. LightGBM LambdaRank optimizes a ranking loss directly. Say which won in your run and why you think so, and show the feature importance.
7. **Honest evaluation.** Time-based folds, features only from before the label week, retrievers refit per fold, simple baselines included. "Repurchase plus trending" is a famously strong H&M baseline.
8. **Production.** Top 12 per customer computed in batch and stored in Postgres; photo search, text search, new-shopper picks and targeting run live in the API with ONNX, so the container has no PyTorch (about 210 MB). Versioned models with an atomic `LATEST` pointer, a table swap in Postgres, scheduled GPU retraining, CI with an end-to-end test, daily monitoring, and an A/B split between the two rankers with click logging. All on free tiers.
9. **What you'd do next** (a good closing answer): train a click model from the logged clicks, add a session model for in-the-moment intent, try a fashion-specific CLIP such as Marqo FashionCLIP (the switch is noted in `configs\full.yaml`, untested), turn ranker scores into purchase probabilities for campaign sizing, and use a proper sequential test for the A/B split.

## Part 15: Changing the words in the app

About 10 minutes, plus a deploy. Almost every word you see in the app lives in one file, `src\fashionrec\serving\static\index.html`. The only other one is `src\fashionrec\serving\reasons.py`, for the short reason under each pick on **For you**. Product names, colours and types come from the H&M data and can't be changed here.

### 15.1 Find and change the words

**Where: laptop** (Notepad)

1. In File Explorer, open the project folder, then `src` > `fashionrec` > `serving` > `static`. Right-click `index.html` > **Open with** > **Notepad**.
2. Press **Ctrl+F**, type a few words exactly as you see them in the app (for example `Clothes picked for you`) and press Enter. Notepad jumps to them.
3. Change only the words themselves. Leave everything around them as it is: the `<` and `>` signs, anything written like `id="..."`, `class="..."` or `data-tab="..."`, the quote marks around a sentence, and anything inside `${ }`.
4. Repeat for every change, then **File** > **Save** (Ctrl+S).

Rules that keep the page working:

- Words between `>` and `<`, like `<h2>Shop by photo</h2>`: change freely.
- Words in quotes inside the script at the bottom, like `"No close matches."`: change the words, keep both quote marks. Don't type a `"` inside them; use a `'` instead.
- Words between backticks, like `` `Results for "${q}"` ``: change the words, keep the backticks and keep `${q}` (it's where the app puts the shopper's search).
- `&amp;` shows as &, and `&times;` is the × close button. Type & as `&amp;` in the top part of the file.
- Grey hint text in a box is the `placeholder="..."` next to it: change the words inside its quotes.

### 15.2 What to search for

| In the app | Search for (Ctrl+F) | Notes |
| --- | --- | --- |
| Browser tab name | `Fitted · Fashion Recommender` | Inside `<title>` near the top |
| Logo | `Fitted<span` | Change only the word `Fitted` before `<span` |
| Text next to the logo (shop) | `Clothes picked for you` | It appears twice: once in the header, once in the script (the script one wins). Change both |
| Text next to the logo (team) | `Merchandising and marketing` | In the script |
| Small TEAM badge | `>TEAM<` |  |
| Tab names | `>For you<`, `>New shopper<`, `>Shop by photo<`, `>Search<`, `>Campaign targeting<`, `>Model report<` |  |
| Back to the shop link | `Back to the shop` |  |
| For you: heading and line under it | `<h2>Picked for you`, `Your top 12` |  |
| For you: customer panel | `Demo: sign in as a customer`, `This demo has no real logins`, `Show other customers`, `Or paste a customer id`, `>Go<`, `Choose a customer to sign in.` |  |
| For you: section titles | `Picked for you`, `Your recent purchases`, `Bestsellers right now` | `Picked for you` appears in several places; Notepad's Find Next (F3) steps through them |
| For you: messages | `No recent purchases.`, `No stored picks`, `This customer is in the`, `Previewing`, `We couldn't find that customer.` |  |
| Reason under each pick | `Recommended for you`, `Bought before`, `Trending this week` and the other lines | In `reasons.py`, not index.html. Change the words only; keep the order and the number of lines |
| New shopper page | `New here? Tap what you like`, `Heart a few products`, `Nothing liked yet`, `Start over`, `Trending now`, `No more picks right now.` |  |
| Shop by photo page | `<h2>Shop by photo`, `Upload a photo of an outfit`, `Drop a photo here`, `Drop another photo`, `Closest products`, `Searching…`, `No close matches.`, `That file isn't a photo` |  |
| Search page | `Describe it`, `Say what you're after`, `e.g. black wool coat`, `Results for`, `No products match. Try other words.` |  |
| Search suggestion buttons | `"black wool coat", "striped summer top"` | One list in the script; keep each one in quotes with commas between |
| Every How this works box | `How this works` | The paragraph under each one is its text |
| Team key page | `<h2>Team tools`, `Campaign targeting and the model report are for`, `placeholder="Team key"`, `>Open<`, `That key didn't work.` |  |
| Campaign targeting page | `Who should we send this to?`, `Pick a product, even a new one`, `Article id, or describe`, `Build audience`, `Matching products: pick one`, `New arrivals` |  |
| Model report page | `How well does it work?`, `Offline evaluation on the final week` |  |
| Product window (after clicking a product) | `You may also like`, `Nothing similar on sale right now.` |  |
| Footer | `Fitted is a demo shop`, `>Team tools<` |  |
| Loading and error messages | `Loading…`, `Nothing here yet.`, `The shop couldn't load.`, `Please check what you typed.` |  |

### 15.3 Check on the laptop first

**Where: laptop** (PowerShell, in the project folder)

```
.\fr serve
```

Open http://localhost:8080 and look at the pages you changed (this uses the small sample shop from Part 2, so the products differ, but the words are the same). If a page is blank or a button stops working, a quote mark or `<` was probably deleted: undo with Ctrl+Z in Notepad, save, and refresh. Press Ctrl+C in PowerShell to stop the app, then:

```
.\fr test
```

It should end with `41 passed`.

### 15.4 Put the changes live

**Where: laptop** (PowerShell), then **browser** (GitHub)

```
git add .
git commit -m "Change the app's wording"
git push
```

The push runs **ci**, and when it's green, **deploy** runs by itself (if no ci run appears within a minute, start **deploy** by hand as in 10.1). When deploy is green, open the app and press **Ctrl+F5** once, so the browser loads the new page instead of the copy it kept.

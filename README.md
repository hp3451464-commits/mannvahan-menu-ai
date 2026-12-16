# MannVahan Menu Editor

A Streamlit app for reading and editing menu-card images with OCR, English or
romanized Marathi commands, font matching, and staff/manager approval.

## Run locally

Install the system Tesseract OCR executable, then install the Python packages:

```powershell
py -3 -m pip install -r requirements.txt
py -3 setup_users.py
py -3 -m streamlit run app.py
```

`setup_users.py` securely prompts for account passwords. Create at least one
staff and one manager account. Passwords must be at least 12 characters.

## Deploy

The app can be selected from this repository in Streamlit Community Cloud.
Choose `app.py` as the entry point; the Python and OS dependencies are listed
in `requirements.txt` and `packages.txt`.

**Important:** this app currently stores accounts, approval history, and menu
images in local SQLite/files under `data/`. Streamlit Community Cloud's local
filesystem is not durable, so a restart or rebuild can erase that data. The
database and image storage are suitable for demos only, not production sales.

### First-time Community Cloud accounts

In the app's **Manage app → Settings → Secrets** section, add your own
usernames and strong passwords (at least 12 characters):

```toml
[initial_users]
manager_username = "manager"
manager_password = "replace-with-a-private-manager-password"
staff_username = "staff"
staff_password = "replace-with-a-private-staff-password"
```

The app creates these accounts only when its database has no users. Secrets
are not in this repository. If the Cloud database is reset, the accounts are
recreated from these values, so password changes made in the app will not
survive that reset. Do not reuse passwords from other services. For sales,
move accounts, approvals, and images to persistent database and file storage.

### Staff content safety screening

Normal edits still require manager approval. Before a staff edit can be
interpreted, a local word filter checks the commands and detected OCR text.
The source image is sent to Anthropic's Claude API for a nudity/sexual-content
screen. Add the API key in Streamlit **Manage app → Settings → Secrets**:

```toml
[anthropic]
api_key = "your-private-anthropic-api-key"
model = "claude-haiku-5-5"
```

Keep the key private and never commit it. The API may incur charges, and the
source image is sent to Anthropic for screening. If a submission is flagged,
the edit is blocked and staff is warned. A manager can review the alert and
commands, but flagged image files are not retained or displayed. If screening
fails after a key has been configured, edits are blocked instead of bypassing
the check. If no key is configured, the app uses free local OCR/text screening
and sends every edit to the manager; image content is not automatically
screened in this mode. The local word filter is limited and can have false
positives or miss obfuscated/unknown terms; safety screening does not replace
manager review.

### Staff edit allowance

When Claude image screening is configured, each staff account may save three
private edited images per cycle. These saves are available only to that staff
account and do not change the Current Menu. The next edit must be submitted to
a manager; approving it updates the Current Menu and resets that staff member's
allowance to three private saves. Rejected or stale requests do not reset the
allowance. Without Claude configured, every edit requires manager approval.

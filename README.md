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
interactive account setup script also requires a terminal and cannot be run
from the Cloud dashboard. Use this deployment only as a demo until persistent
database and image storage, plus secure initial account provisioning, are
configured. Do not commit `data/`, passwords, or Streamlit secrets to this
public repository.

import os
import pickle
import base64
from email.mime.text import MIMEText

from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from google.auth.transport.requests import Request

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from openai import OpenAI
from openai_key import OPENAI_API_KEY

# ================== CONFIG ==================
SCOPES = ['https://www.googleapis.com/auth/gmail.modify']
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
client = OpenAI()

# ================== AUTH ==================
def authenticate_gmail():
    creds = None

    if os.path.exists('token.pickle'):
        with open('token.pickle', 'rb') as token:
            creds = pickle.load(token)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                'credentials.json', SCOPES)
            creds = flow.run_local_server(port=0)

        with open('token.pickle', 'wb') as token:
            pickle.dump(creds, token)

    return build('gmail', 'v1', credentials=creds)

# ================== READ EMAIL ==================
def read_emails(service):
    results = service.users().messages().list(userId='me', maxResults=5).execute()
    messages = results.get('messages', [])

    email_data = []

    for msg in messages:
        txt = service.users().messages().get(userId='me', id=msg['id']).execute()
        headers = txt['payload']['headers']

        subject = next((h['value'] for h in headers if h['name'] == 'Subject'), "")
        sender = next((h['value'] for h in headers if h['name'] == 'From'), "")

        email_data.append({
            "id": msg['id'],
            "subject": subject,
            "from": sender
        })

    return email_data

# ================== LOAD KB ==================
def load_kb():
    if os.path.exists("faiss_index"):
        return FAISS.load_local("faiss_index", OpenAIEmbeddings(), allow_dangerous_deserialization=True)

    loader = PyPDFLoader("Algoacademy Knowledge Base.pdf")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    docs = splitter.split_documents(documents)

    vectorstore = FAISS.from_documents(docs, OpenAIEmbeddings())
    vectorstore.save_local("faiss_index")

    return vectorstore

# ================== SEARCH ==================
def search_kb(db, query):
    results = db.similarity_search(query, k=3)
    return "\n".join([doc.page_content for doc in results])

# ================== GENERATE ==================
def generate_reply(query, context):
    prompt = f"""
You are a professional customer support agent.

User Question:
{query}

Knowledge Base:
{context}

Answer clearly and concisely.
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content

# ================== SEND ==================
def send_reply(service, to_email, reply_text):
    message = MIMEText(reply_text)
    message['to'] = to_email
    message['subject'] = "Re: Your Query"

    raw = base64.urlsafe_b64encode(message.as_bytes()).decode()

    service.users().messages().send(
        userId='me',
        body={'raw': raw}
    ).execute()

# ================== MAIN ==================
def main():
    service = authenticate_gmail()
    db = load_kb()

    emails = read_emails(service)

    for email in emails:

        subject = email["subject"]

        # 🔥 Skip replies
        if "Re:" in subject:
            continue

        print("Processing:", subject)

        context = search_kb(db, subject)
        reply = generate_reply(subject, context)

        send_reply(service, email["from"], reply)

        print("Replied to:", subject)


if __name__ == "__main__":
    main()
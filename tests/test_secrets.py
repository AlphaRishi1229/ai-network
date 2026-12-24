import time

import pytest

from ainet.secrets import find_secrets


@pytest.mark.parametrize("text,name", [
    ("key sk-" + "a"*30, "api-key"), ("sk-proj-Ab_1-" + "a"*20, "api-key"),
    ("ghp_" + "a"*36, "github-token"), ("gho_" + "a"*36, "github-token"), ("github_pat_" + "a"*30, "github-token"),
    ("ghu_" + "a"*36, "github-token"), ("ghs_" + "a"*36, "github-token"), ("ghr_" + "a"*36, "github-token"),
    ("AKIA" + "A"*16, "aws-access-key"), ("-----BEGIN RSA PRIVATE KEY-----", "private-key"),
    ("-----BEGIN PRIVATE KEY-----", "private-key"),
    ("password = hunter2hunter2", "assignment"), ("OPENAI_API_KEY=abcdefgh12345678", "assignment"),
    ("DB_PASSWORD: s3cretvalue99", "assignment"), ('{"password": "hunter2hunter2"}', "assignment"),
    ('API_KEY = "9f8e7d6c5b4a3210"', "assignment"),
    ("client_secret: 'Zx9+Qm4/Lp2=Rt7_vB'", "assignment"),
    ("export GITLAB_TOKEN=glpat-A1b2C3d4E5f6G7h8", "assignment"),
    ("MYSQL_PASSWD=pa55word_prod", "assignment"),
    ('"ApiKey": "AIzaSyD4x9Qk2Lm8Nn3Pp5Rr7"', "assignment"),
    ("x-api-key: 4f9a1c2e8b7d6a05", "assignment"),
    # an earlier name must not swallow the assignment that follows it
    ("token=mysecretpassword: abc12345xyz", "assignment"),
    ("password=" + "a1"*300, "assignment"),
    ("sk-ant-api03-Ab1_cd2-" + "x"*30, "api-key"), ('key="sk-' + "a"*30 + '"', "api-key"),
    ("password = hunter2hunter2.", "assignment"), ("password = hunter2hunter2. Then log in.", "assignment"),
    ('token := "abc12345defg"', "assignment"),
    ('os.environ["API_KEY"] = "abc123def456"', "assignment"),
    ("os.environ['API_KEY'] = 'abc123def456'", "assignment"),
    ('password: str = "hunter2hunter2"', "assignment"), ('password: str="hunter2hunter2"', "assignment"),
    ("password: Base64Str", "assignment"), ("secret: dGhpc2lzYTFzZWNyZXQ=", "assignment"),
    ("AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "assignment"),
    ("accessKey: abcd1234efgh", "assignment"), ("access-key = abcd1234efgh", "assignment"),
    ("SECRET_KEY=abcd1234efgh", "assignment"), ("secretkey=abcd1234efgh", "assignment"),
    ("passwd = abcd1234efgh", "assignment"),
    ("-----BEGIN PGP PRIVATE KEY BLOCK-----", "private-key"),
    ("ASIA" + "B"*16, "aws-access-key"),
    ("sk_live_" + "a1"*8, "api-key"),
    ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NSJ9.c2lnbmF0dXJl", "jwt"),
    ("Authorization: Bearer abcDEF123._~+/-abcDEF", "bearer-token"), ("Bearer\t" + "a1"*10, "bearer-token"),
    ("postgres://admin:s3cretpw@db.example.com:5432/app", "url-credentials"),
    ("https://bob:ghijk1@example.com", "url-credentials"),
    ("Authorization: Bearer abcDEF123456ghiJKL7890", "bearer-token"),
    ("postgres://admin:hunter2pass@db.internal/app", "url-credentials"),
    ("hf_" + "a1"*15, "huggingface-token"),
    *[(f"xox{letter}-" + "1a-"*4, "slack-token") for letter in "baprs"],
    ("AIza" + "a1_-"*8 + "abc", "google-api-key"),
    ("glpat-" + "a1_-"*5, "gitlab-token"),
])
def test_patterns(text, name): assert name in find_secrets(text)


@pytest.mark.parametrize("text", [
    "What is the colour of an apple? The token limit is 4096.",
    'token = response.json()["access_token"]', 'api_key = os.environ["KEY"]',
    "tokens = tokenizer.tokenize(text)", "password: <your-password>", "max_tokens = 12345678",
    "token = get_token2(user)", "secret = settings.SECRET_KEY",
    "password = getpass.getpass()", "token = tokens_v2[0]", "api_key: Optional[str] = None",
    "secret = load_secret_v2(path)", "if token_count == 0:", "password = password_field",
    # one short of each minimum
    "sk-" + "a"*19, "ghp_" + "a"*35, "github_pat_" + "a"*19, "AKIA" + "A"*15, "password = abc1234",
    "-----BEGIN PUBLIC KEY-----",
    "task-specific-instruction-tuning", "risk-based-authentication-flow",
    "token = response2._json", "secret = config_v2.2fa", "token = response2.json()",
    "token = 12345678",
    # the name has to end with a keyword
    "tokenizer = T5TokenizerFast", "tokenizer: cl100k_base", "tokenizer_name: meta-llama/Llama-3-8B",
    'PASSWORD_HASHER = "pbkdf2_sha256"', "secretName: my-tls-secret-2024", "token_ids = input_ids_2",
    "Authorization: Bearer <token>", "https://example.com/path?a=1", "git@github.com:o/r.git",
    "postgres://localhost:5432/db",
    "Bearer authentication/authorization", "Bearer <token>",
    "postgres://user:password@localhost:5432/db", "https://user:secret@example.com",
    "sk_live_" + "a"*15, "risk_live_" + "a"*20, "Bearer " + "1"*19, "https://bob:abcd1@example.com",
    "xeyJ" + "a"*10 + ".eyJ" + "a"*10, "eyJ" + "a"*9 + ".eyJ" + "a"*10,
    "hf_" + "a"*29, "xoxb-" + "1"*9, "xoxz-" + "1"*20, "AIza" + "a"*34, "glpat-" + "a"*19,
])
def test_ordinary_text_and_code_are_not_flagged(text): assert find_secrets(text) == []


def test_names_come_once_each_in_a_fixed_order():
    text = "\n".join([
        "glpat-" + "a"*20, "AIza" + "a"*35, "xoxb-" + "1"*10, "hf_" + "a"*30,
        "password = hunter2hunter2", "https://bob:ghijk1@example.com", "Bearer " + "a1"*10,
        "eyJ" + "a"*10 + ".eyJ" + "a"*10, "-----BEGIN EC PRIVATE KEY-----", "AKIA" + "A"*16,
        "ghp_" + "a"*36, "sk-" + "a"*30,
    ])
    assert find_secrets(text + "\n" + text) == [
        "api-key", "github-token", "huggingface-token", "slack-token", "google-api-key", "gitlab-token",
        "aws-access-key", "private-key",
        "jwt", "bearer-token", "url-credentials", "assignment"]


@pytest.mark.parametrize("text", [
    "a"*200_000, "-"*200_000, "="*200_000, " "*200_000,
    # not single characters, but these are what make a naive pattern quadratic
    "token"*40_000, "token="*33_000 + ".", "token" + " "*200_000, "-----BEGIN " + "A"*200_000,
    "eyJ"*70_000, ".eyJ"*50_000, "eyJ" + "a"*200_000, "Bearer " * 30_000, "Bearer" + " "*200_000,
    "://"*70_000, "://a:" + "a"*200_000, "token:"*33_000, "token:" + " "*200_000, "token: " + "a"*200_000,
    "hf_"*70_000, ("hf_" + "a"*29 + " ")*7_000, "xoxb-"*40_000, ("xoxb-" + "a"*9 + " ")*14_000,
    "AIza"*50_000, ("AIza" + "a"*34 + " ")*5_200, "glpat-"*34_000, ("glpat-" + "a"*19 + " ")*8_000,
], ids=["a", "dash", "equals", "space", "names", "assignments", "gap", "begin",
        "jwt-run", "jwt-dots", "jwt-long", "bearers", "bearer-gap",
        "urls", "url-long", "annotations", "annotation-gap", "annotation-long",
        "hf-run", "hf-short", "slack-run", "slack-short", "google-run", "google-short", "gitlab-run", "gitlab-short"])
def test_long_input_is_fast(text):
    start = time.perf_counter()
    find_secrets(text)
    assert time.perf_counter() - start < 1

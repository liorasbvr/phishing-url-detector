"""
Extracts offline-computable URL-structure features, matching exactly what
the model was trained on (see train.py -- NETWORK_DEPENDENT_COLUMNS are
excluded so training and serving stay consistent; no live DNS/WHOIS/TLS
lookups are performed).

Two real bugs were found and fixed while validating this against the
training data's own class-conditional feature statistics: (1) the training
data's URL strings excluded the scheme prefix, and (2) the dataset uses -1
as a "not applicable" sentinel for directory/file/params fields when a URL
has no path, no file, or no query string -- not 0. Both are fixed here and
verified against real averages computed from data/phishing_raw.csv.
"""
from urllib.parse import urlparse
import re
import tldextract

SPECIAL_CHARS = {
    "dot": ".", "hyphen": "-", "underline": "_", "slash": "/",
    "questionmark": "?", "equal": "=", "at": "@", "and": "&",
    "exclamation": "!", "space": " ", "tilde": "~", "comma": ",",
    "plus": "+", "asterisk": "*", "hashtag": "#", "dollar": "$",
    "percent": "%",
}


def _char_counts(segment: str, prefix: str) -> dict:
    return {f"qty_{name}_{prefix}": segment.count(char) for name, char in SPECIAL_CHARS.items()}


def extract_features(url: str) -> dict:
    if not url.startswith(("http://", "https://")):
        full_url = "http://" + url
    else:
        full_url = url

    parsed = urlparse(full_url)
    domain = parsed.netloc
    path = parsed.path or ""
    directory = "/".join(path.split("/")[:-1]) if "/" in path.strip("/") else ""
    file_part = path.rsplit("/", 1)[-1] if path.strip("/") else ""
    params = parsed.query or ""
    url_no_scheme = full_url.split("://", 1)[-1]

    features = {}
    features.update(_char_counts(url_no_scheme, "url"))
    ext = tldextract.extract(full_url)
    features["qty_tld_url"] = 1 if ext.suffix else 0
    features["length_url"] = len(url_no_scheme)

    features.update(_char_counts(domain, "domain"))
    features["qty_vowels_domain"] = sum(domain.lower().count(v) for v in "aeiou")
    features["domain_length"] = len(domain)
    features["domain_in_ip"] = 1 if re.match(r"^\d+\.\d+\.\d+\.\d+$", domain.split(":")[0]) else 0
    features["server_client_domain"] = 1 if ("server" in domain.lower() or "client" in domain.lower()) else 0

    if directory:
        features.update(_char_counts(directory, "directory"))
        features["directory_length"] = len(directory)
    else:
        features.update({f"qty_{n}_directory": -1 for n in SPECIAL_CHARS})
        features["directory_length"] = -1

    if file_part:
        features.update(_char_counts(file_part, "file"))
        features["file_length"] = len(file_part)
    else:
        features.update({f"qty_{n}_file": -1 for n in SPECIAL_CHARS})
        features["file_length"] = -1

    if params:
        features.update(_char_counts(params, "params"))
        features["params_length"] = len(params)
        features["tld_present_params"] = 1 if re.search(r"\.\w{2,}", params) else 0
        features["qty_params"] = len(params.split("&"))
    else:
        features.update({f"qty_{n}_params": -1 for n in SPECIAL_CHARS})
        features["params_length"] = -1
        features["tld_present_params"] = -1
        features["qty_params"] = -1

    features["email_in_url"] = 1 if re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", url_no_scheme) else 0
    features["url_shortened"] = 1 if domain.lower() in {
        "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd"
    } else 0

    return features


def features_to_ordered_list(features: dict, column_order: list) -> list:
    return [features.get(col, 0) for col in column_order]
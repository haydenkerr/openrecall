import os
from datetime import date, datetime, time as dt_time, timedelta
from threading import Thread
from urllib.parse import urlparse

import numpy as np
from flask import (
    Flask,
    abort,
    redirect,
    render_template_string,
    request,
    send_from_directory,
    url_for,
)
from jinja2 import BaseLoader

from openrecall.config import appdata_folder, screenshots_path
from openrecall.database import (
    create_db,
    delete_entries_between,
    get_all_entries,
    get_day_counts,
    get_entries_meta_between,
)
from openrecall.nlp import cosine_similarity, get_embedding
from openrecall.screenshot import record_screenshots_thread
from openrecall.utils import human_readable_time, timestamp_to_human_readable

app = Flask(__name__)

app.jinja_env.filters["human_readable_time"] = human_readable_time
app.jinja_env.filters["timestamp_to_human_readable"] = timestamp_to_human_readable

base_template = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>OpenRecall</title>
  <!-- Bootstrap CSS -->
  <link href="https://stackpath.bootstrapcdn.com/bootstrap/4.5.2/css/bootstrap.min.css" rel="stylesheet">
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.3.0/font/bootstrap-icons.css">
  <style>
    .slider-container {
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 20px;
    }
    .slider {
      width: 80%;
    }
    .slider-value {
      margin-top: 10px;
      font-size: 1.2em;
    }
    .image-container {
      margin-top: 20px;
      text-align: center;
    }
    .image-container img {
      max-width: 100%;
      height: auto;
    }
    .filter-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      margin: 16px 0 8px;
    }
    .filter-bar .form-control { width: auto; }
    .filter-bar .divider { width: 1px; height: 24px; background: #dee2e6; margin: 0 6px; }
  </style>
</head>
<body>
<nav class="navbar navbar-light bg-light">
  <div class="container">
    <form class="form-inline my-2 my-lg-0 w-100 d-flex" action="/search" method="get">
      <input class="form-control flex-grow-1 mr-sm-2" type="search" name="q" placeholder="Search" aria-label="Search">
      <button class="btn btn-outline-secondary my-2 my-sm-0" type="submit">
        <i class="bi bi-search"></i>
      </button>
    </form>
  </div>
</nav>
{% block content %}

{% endblock %}

  <!-- Bootstrap and jQuery JS -->
  <script src="https://code.jquery.com/jquery-3.5.1.slim.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/@popperjs/core@2.5.3/dist/umd/popper.min.js"></script>
  <script src="https://stackpath.bootstrapcdn.com/bootstrap/4.5.2/js/bootstrap.min.js"></script>
  
</body>
</html>
"""


class StringLoader(BaseLoader):
    def get_source(self, environment, template):
        if template == "base_template":
            return base_template, None, lambda: True
        return None, None, None


app.jinja_env.loader = StringLoader()


def _parse_date(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return date.today()


def _parse_time(value: str, default: dt_time) -> dt_time:
    try:
        return datetime.strptime(value, "%H:%M").time()
    except (TypeError, ValueError):
        return default


def _local_ts(d: date, t: dt_time) -> int:
    """Unix timestamp for a local date + time."""
    return int(datetime.combine(d, t).timestamp())


def _same_origin() -> bool:
    """Reject cross-site form posts (e.g. a web page silently POSTing a delete)."""
    origin = request.headers.get("Origin") or request.headers.get("Referer")
    if not origin:
        return True
    return urlparse(origin).netloc == request.host


@app.route("/")
def timeline():
    selected_date = _parse_date(request.args.get("date"))
    start_str = request.args.get("start") or ""
    end_str = request.args.get("end") or ""
    start_t = _parse_time(start_str, dt_time(0, 0))
    end_t = _parse_time(end_str, dt_time(23, 59))

    range_start = _local_ts(selected_date, start_t)
    # End time is inclusive of the whole minute (11:30 -> up to 11:30:59)
    range_end = _local_ts(selected_date, end_t) + 60

    entries = get_entries_meta_between(range_start, range_end)
    day_counts = get_day_counts()

    return render_template_string(
        """
{% extends "base_template" %}
{% block content %}
<div class="container">
  <form class="filter-bar" method="get" action="/">
    <a class="btn btn-outline-secondary btn-sm" href="/?date={{ prev_date }}&start={{ start }}&end={{ end }}" title="Previous day"><i class="bi bi-chevron-left"></i></a>
    <input type="date" class="form-control form-control-sm" name="date" value="{{ selected_date }}" onchange="this.form.submit()">
    <a class="btn btn-outline-secondary btn-sm" href="/?date={{ next_date }}&start={{ start }}&end={{ end }}" title="Next day"><i class="bi bi-chevron-right"></i></a>
    <a class="btn btn-outline-secondary btn-sm" href="/">Today</a>
    {% if day_counts %}
    <select class="form-control form-control-sm" style="width:auto" onchange="if(this.value) location.href='/?date='+this.value">
      <option value="">Jump to a day&hellip;</option>
      {% for day, count in day_counts %}
        <option value="{{ day }}" {% if day == selected_date|string %}selected{% endif %}>{{ day }} ({{ count }})</option>
      {% endfor %}
    </select>
    {% endif %}
    <span class="divider"></span>
    <label class="mb-0 small text-muted" for="start">From</label>
    <input type="time" class="form-control form-control-sm" id="start" name="start" value="{{ start }}">
    <label class="mb-0 small text-muted" for="end">to</label>
    <input type="time" class="form-control form-control-sm" id="end" name="end" value="{{ end }}">
    <button class="btn btn-primary btn-sm" type="submit">Apply</button>
    {% if start or end %}
      <a class="btn btn-link btn-sm" href="/?date={{ selected_date }}">Clear times</a>
    {% endif %}
    <a class="btn btn-outline-danger btn-sm ml-auto" href="/manage"><i class="bi bi-trash"></i> Clear old images</a>
  </form>

  <div class="text-muted small mb-2">
    {{ selected_date.strftime('%A %d %B %Y') }}{% if start or end %}, {{ start or '00:00' }}&ndash;{{ end or '23:59' }}{% endif %}
    &middot; {{ entries|length }} screenshot{{ '' if entries|length == 1 else 's' }}
  </div>

{% if entries|length > 0 %}
    <div class="slider-container">
      <input type="range" class="slider custom-range" id="discreteSlider" min="0" max="{{entries|length - 1}}" step="1" value="{{entries|length - 1}}">
      <div class="slider-value" id="sliderValue"></div>
      <div class="small text-muted" id="entryMeta"></div>
    </div>
    <div class="image-container">
      <a id="timestampLink" href="#" target="_blank"><img id="timestampImage" alt="Image for timestamp"></a>
    </div>
  <script>
    // entries are newest first; slider far right = newest
    const entries = {{ entries|tojson }};
    const slider = document.getElementById('discreteSlider');
    const sliderValue = document.getElementById('sliderValue');
    const entryMeta = document.getElementById('entryMeta');
    const timestampImage = document.getElementById('timestampImage');
    const timestampLink = document.getElementById('timestampLink');

    function show() {
      const [timestamp, app, title] = entries[entries.length - 1 - slider.value];
      sliderValue.textContent = new Date(timestamp * 1000).toLocaleString();
      entryMeta.textContent = [app, title].filter(Boolean).join(' — ');
      timestampImage.src = `/static/${timestamp}.webp`;
      timestampLink.href = `/static/${timestamp}.webp`;
    }
    slider.addEventListener('input', show);
    slider.value = entries.length - 1;
    show();
  </script>
{% else %}
  <div class="alert alert-info" role="alert">
    No screenshots for this {% if start or end %}time range{% else %}day{% endif %}.
  </div>
{% endif %}
</div>
{% endblock %}
""",
        entries=entries,
        day_counts=day_counts,
        selected_date=selected_date,
        prev_date=selected_date - timedelta(days=1),
        next_date=selected_date + timedelta(days=1),
        start=start_str if request.args.get("start") else "",
        end=end_str if request.args.get("end") else "",
    )


def _screenshot_files_by_day():
    """Group screenshot files on disk by local day: {day: (count, bytes)}."""
    stats = {}
    try:
        names = os.listdir(screenshots_path)
    except OSError:
        return stats
    for name in names:
        stem, ext = os.path.splitext(name)
        if ext.lower() != ".webp" or not stem.isdigit():
            continue
        day = datetime.fromtimestamp(int(stem)).date().isoformat()
        try:
            size = os.path.getsize(os.path.join(screenshots_path, name))
        except OSError:
            size = 0
        count, total = stats.get(day, (0, 0))
        stats[day] = (count + 1, total + size)
    return stats


def _delete_range(start: int, end: int) -> tuple:
    """Delete DB rows and image files with start <= timestamp < end."""
    delete_entries_between(start, end)
    files_removed, bytes_freed = 0, 0
    for name in os.listdir(screenshots_path):
        stem, ext = os.path.splitext(name)
        if ext.lower() != ".webp" or not stem.isdigit():
            continue
        if start <= int(stem) < end:
            path = os.path.join(screenshots_path, name)
            try:
                bytes_freed += os.path.getsize(path)
                os.remove(path)
                files_removed += 1
            except OSError as e:
                print(f"Could not delete {path}: {e}")
    return files_removed, bytes_freed


def _human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


app.jinja_env.filters["human_size"] = _human_size


@app.route("/manage")
def manage():
    disk = _screenshot_files_by_day()
    db_counts = dict(get_day_counts())
    days = sorted(set(disk) | set(db_counts), reverse=True)
    rows = [(d, disk.get(d, (0, 0))[0], disk.get(d, (0, 0))[1]) for d in days]
    total_files = sum(r[1] for r in rows)
    total_bytes = sum(r[2] for r in rows)
    default_cutoff = (date.today() - timedelta(days=7)).isoformat()

    return render_template_string(
        """
{% extends "base_template" %}
{% block content %}
<div class="container" style="max-width: 760px">
  <div class="d-flex align-items-center my-3">
    <a href="/" class="btn btn-outline-secondary btn-sm mr-3"><i class="bi bi-arrow-left"></i> Timeline</a>
    <h5 class="mb-0">Clear old images</h5>
  </div>

  {% if msg %}<div class="alert alert-success">{{ msg }}</div>{% endif %}

  <p class="text-muted">{{ total_files }} screenshots using {{ total_bytes|human_size }}. Deleting removes both the images and their search data, and can't be undone.</p>

  <form method="post" action="/delete" class="form-inline mb-4 p-3 border rounded"
        onsubmit="return confirm('Permanently delete every screenshot taken before ' + this.before.value + '?');">
    <label class="mr-2" for="before">Delete everything before</label>
    <input type="date" class="form-control form-control-sm mr-2" id="before" name="before" value="{{ default_cutoff }}" required>
    <button class="btn btn-danger btn-sm" type="submit"><i class="bi bi-trash"></i> Delete</button>
  </form>

  {% if rows %}
  <table class="table table-sm">
    <thead><tr><th>Day</th><th class="text-right">Screenshots</th><th class="text-right">Size</th><th></th></tr></thead>
    <tbody>
    {% for day, count, size in rows %}
      <tr>
        <td><a href="/?date={{ day }}">{{ day }}</a></td>
        <td class="text-right">{{ count }}</td>
        <td class="text-right">{{ size|human_size }}</td>
        <td class="text-right">
          <form method="post" action="/delete" class="d-inline"
                onsubmit="return confirm('Permanently delete all {{ count }} screenshots from {{ day }}?');">
            <input type="hidden" name="day" value="{{ day }}">
            <button class="btn btn-outline-danger btn-sm" type="submit" title="Delete this day"><i class="bi bi-trash"></i></button>
          </form>
        </td>
      </tr>
    {% endfor %}
    </tbody>
  </table>
  {% else %}
    <div class="alert alert-info">No screenshots stored.</div>
  {% endif %}
</div>
{% endblock %}
""",
        rows=rows,
        total_files=total_files,
        total_bytes=total_bytes,
        default_cutoff=default_cutoff,
        msg=request.args.get("msg"),
    )


@app.route("/delete", methods=["POST"])
def delete():
    if not _same_origin():
        abort(403)
    if request.form.get("day"):
        d = _parse_date(request.form["day"])
        start = _local_ts(d, dt_time(0, 0))
        end = _local_ts(d + timedelta(days=1), dt_time(0, 0))
        label = f"from {d.isoformat()}"
    elif request.form.get("before"):
        d = _parse_date(request.form["before"])
        start = 0
        end = _local_ts(d, dt_time(0, 0))
        label = f"before {d.isoformat()}"
    else:
        abort(400)

    files_removed, bytes_freed = _delete_range(start, end)
    msg = f"Deleted {files_removed} screenshots {label}, freed {_human_size(bytes_freed)}."
    return redirect(url_for("manage", msg=msg))


@app.route("/search")
def search():
    q = request.args.get("q")
    entries = get_all_entries()
    embeddings = [entry.embedding for entry in entries]
    query_embedding = get_embedding(q)
    similarities = [cosine_similarity(query_embedding, emb) for emb in embeddings]

    MIN_SIMILARITY = 0.35
    MAX_RESULTS = 50

    results = [
      (entry, score)
      for entry, score in zip(entries, similarities)
      if score >= MIN_SIMILARITY
    ]

    results.sort(key=lambda x: x[1], reverse=True)

    sorted_entries = [entry for entry, score in results[:MAX_RESULTS]]

    return render_template_string(
        """
{% extends "base_template" %}
{% block content %}
    <div class="container">
        <div class="row">
            {% for entry in entries %}
                <div class="col-md-3 mb-4">
                    <div class="card">
                        <a href="#" data-toggle="modal" data-target="#modal-{{ loop.index0 }}">
                            <img src="/static/{{ entry['timestamp'] }}.webp" alt="Image" class="card-img-top">
                        </a>
                    </div>
                </div>
                <div class="modal fade" id="modal-{{ loop.index0 }}" tabindex="-1" role="dialog" aria-labelledby="exampleModalLabel" aria-hidden="true">
                    <div class="modal-dialog modal-xl" role="document" style="max-width: none; width: 100vw; height: 100vh; padding: 20px;">
                        <div class="modal-content" style="height: calc(100vh - 40px); width: calc(100vw - 40px); padding: 0;">
                            <div class="modal-body" style="padding: 0;">
                                <img src="/static/{{ entry['timestamp'] }}.webp" alt="Image" style="width: 100%; height: 100%; object-fit: contain; margin: 0 auto;">
                            </div>
                        </div>
                    </div>
                </div>
            {% endfor %}
        </div>
    </div>
{% endblock %}
""",
        entries=sorted_entries,
    )


@app.route("/static/<filename>")
def serve_image(filename):
    return send_from_directory(screenshots_path, filename)


if __name__ == "__main__":
    create_db()

    print(f"Appdata folder: {appdata_folder}")

    # Start the thread to record screenshots
    t = Thread(target=record_screenshots_thread)
    t.start()

    app.run(port=8082)

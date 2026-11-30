const palette = [
  "#38bdf8",
  "#a78bfa",
  "#34d399",
  "#fbbf24",
  "#f87171",
  "#f472b6",
];

const statusStyles = {
  queued: "bg-amber-500/20 text-amber-300",
  running: "bg-sky-500/20 text-sky-300",
  completed: "bg-emerald-500/20 text-emerald-300",
  failed: "bg-rose-500/20 text-rose-300",
  cancelled: "bg-slate-500/20 text-slate-300",
};

let videosMap = {};
let speedChartInstance = null;
let trajectoryChartInstance = null;

async function refreshAll() {
  const [videosRes, jobsRes] = await Promise.all([
    fetch("/videos?limit=30"),
    fetch("/jobs?limit=30"),
  ]);

  if (!videosRes.ok || !jobsRes.ok) {
    return;
  }

  const videos = await videosRes.json();
  const jobs = await jobsRes.json();

  videosMap = {};

  for (const video of videos) {
    videosMap[video.id] = video;
  }

  renderJobs(jobs);
}

function renderJobs(jobs) {
  const container = document.getElementById("jobsList");

  if (!jobs.length) {
    container.innerHTML = `
      <p class="text-slate-500">
        Задач пока нет. Загрузите видео в форме выше.
      </p>
    `;

    return;
  }

  container.innerHTML = jobs
    .map((job) => {
      const video = videosMap[job.video_id] || {};
      const badge = statusStyles[job.status] || statusStyles.queued;

      const viewButton =
        job.status === "completed"
          ? `
            <button
              onclick="inspectVideo('${job.video_id}')"
              class="px-2.5 py-1 rounded bg-emerald-500/20 text-emerald-300 hover:bg-emerald-500/30 cursor-pointer shrink-0"
            >
              Открыть
            </button>
          `
          : "";

      const errorHtml = job.error_message
        ? `
          <p class="text-rose-400 mt-1 text-[11px] break-all">
            ${escapeHtml(job.error_message)}
          </p>
        `
        : "";

      return `
        <div class="flex items-start justify-between gap-3 p-3 rounded-lg bg-slate-800/60 border border-slate-700">
          <div class="min-w-0">
            <div class="flex items-center gap-2">
              <span class="font-medium text-slate-100 truncate">
                ${escapeHtml(video.original_filename || job.video_id)}
              </span>

              <span class="px-2 py-0.5 rounded text-[10px] uppercase tracking-wide ${badge}">
                ${escapeHtml(job.status)}
              </span>
            </div>

            <p class="text-xs text-slate-400 mt-1 truncate">
              ${escapeHtml(video.user_comment || "Без комментария")}
            </p>

            <p class="text-[11px] text-slate-500 mt-1">
              Конфиг: ${escapeHtml(job.config_name)} •
              ${job.offline_mode ? "Offline" : "Realtime"}
            </p>

            ${errorHtml}
          </div>

          ${viewButton}
        </div>
      `;
    })
    .join("");
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function inspectVideo(videoId) {
  const [summaryResponse, telemetryResponse] = await Promise.all([
    fetch(`/videos/${videoId}/summary`),
    fetch(`/videos/${videoId}/telemetry`),
  ]);

  if (!summaryResponse.ok || !telemetryResponse.ok) {
    alert("Данные телеметрии ещё не готовы.");
    return;
  }

  const summaryPayload = await summaryResponse.json();
  const telemetry = await telemetryResponse.json();
  const summary = summaryPayload.summary || {};

  document.getElementById("emptyState").classList.add("hidden");
  document.getElementById("analyticsPanel").classList.remove("hidden");

  const video = videosMap[videoId] || {};

  document.getElementById("resultTitle").textContent =
    video.original_filename || `Видео ${videoId}`;

  document.getElementById("resultComment").textContent =
    summaryPayload.user_comment
      ? `Комментарий: «${summaryPayload.user_comment}»`
      : "Комментарий не указан";

  const resultUrl = `/videos/${videoId}/result`;

  const videoElement = document.getElementById("resultVideo");
  videoElement.src = resultUrl;

  document.getElementById("downloadBtn").href = resultUrl;

  document.getElementById("kpiTracks").textContent =
    summary.unique_tracks ?? 0;

  document.getElementById("kpiAvgSpeed").textContent =
    `${(summary.avg_speed_kmh ?? 0).toFixed(1)} км/ч`;

  document.getElementById("kpiMaxSpeed").textContent =
    `${(summary.max_speed_kmh ?? 0).toFixed(1)} км/ч`;

  document.getElementById("kpiLatency").textContent =
    `${(summary.p95_latency_ms ?? 0).toFixed(1)} мс`;

  renderCharts(telemetry.tracks || []);
}

function renderCharts(tracks) {
  const topTracks = [...tracks]
    .sort(
      (a, b) =>
        (b.samples?.length || 0) - (a.samples?.length || 0)
    )
    .slice(0, 6);

  if (speedChartInstance) {
    speedChartInstance.destroy();
  }

  if (trajectoryChartInstance) {
    trajectoryChartInstance.destroy();
  }

  const speedDatasets = topTracks.map((track, index) => ({
    label: `Track #${track.track_id}`,
    data: (track.samples || []).map((point) => ({
      x: point.frame_id,
      y: point.speed_kmh,
    })),
    borderColor: palette[index % palette.length],
    backgroundColor: palette[index % palette.length],
    tension: 0.25,
    pointRadius: 1.5,
  }));

  speedChartInstance = new Chart(
    document.getElementById("speedChart"),
    {
      type: "line",
      data: {
        datasets: speedDatasets,
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            type: "linear",
            title: {
              display: true,
              text: "Кадр (Frame ID)",
              color: "#94a3b8",
            },
            ticks: {
              color: "#94a3b8",
            },
            grid: {
              color: "#1e293b",
            },
          },
          y: {
            title: {
              display: true,
              text: "Скорость (км/ч)",
              color: "#94a3b8",
            },
            ticks: {
              color: "#94a3b8",
            },
            grid: {
              color: "#1e293b",
            },
          },
        },
        plugins: {
          legend: {
            labels: {
              color: "#e2e8f0",
            },
          },
        },
      },
    }
  );

  const trajectoryDatasets = topTracks.map((track, index) => ({
    label: `Track #${track.track_id}`,
    data: (track.samples || []).map((point) => ({
      x: point.world_x_m,
      y: point.world_y_m,
    })),
    borderColor: palette[index % palette.length],
    backgroundColor: palette[index % palette.length],
    showLine: true,
    tension: 0.2,
    pointRadius: 2,
  }));

  trajectoryChartInstance = new Chart(
    document.getElementById("trajectoryChart"),
    {
      type: "scatter",
      data: {
        datasets: trajectoryDatasets,
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            title: {
              display: true,
              text: "X — ширина дороги (м)",
              color: "#94a3b8",
            },
            ticks: {
              color: "#94a3b8",
            },
            grid: {
              color: "#1e293b",
            },
          },
          y: {
            title: {
              display: true,
              text: "Y — дистанция от камеры (м)",
              color: "#94a3b8",
            },
            ticks: {
              color: "#94a3b8",
            },
            grid: {
              color: "#1e293b",
            },
          },
        },
        plugins: {
          legend: {
            labels: {
              color: "#e2e8f0",
            },
          },
        },
      },
    }
  );
}

document
  .getElementById("uploadForm")
  .addEventListener("submit", async (event) => {
    event.preventDefault();

    const submitButton = document.getElementById("submitBtn");

    submitButton.disabled = true;
    submitButton.textContent =
      "Загрузка и постановка в очередь...";

    try {
      const fileInput = document.getElementById("videoFile");
      const streamUrl = document
        .getElementById("streamUrl")
        .value.trim();

      if (!fileInput.files.length && !streamUrl) {
        alert("Выберите файл или укажите URL видеопотока.");
        return;
      }

      const uploadData = new FormData();

      if (fileInput.files.length > 0) {
        uploadData.append("file", fileInput.files[0]);
      }

      if (streamUrl) {
        uploadData.append("stream_url", streamUrl);
      }

      const userComment = document
        .getElementById("userComment")
        .value.trim();

      if (userComment) {
        uploadData.append("user_comment", userComment);
      }

      const uploadResponse = await fetch(
        "/videos/upload",
        {
          method: "POST",
          body: uploadData,
        }
      );

      if (!uploadResponse.ok) {
        const error = await uploadResponse.json();
        alert(error.detail || "Ошибка загрузки видео");
        return;
      }

      const video = await uploadResponse.json();

      const jobResponse = await fetch("/jobs", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          video_id: video.id,
          config_name:
            document
              .getElementById("configName")
              .value.trim() || "camera_calibration.yaml",
          offline_mode: document
            .getElementById("offlineMode")
            .checked,
        }),
      });

      if (!jobResponse.ok) {
        const error = await jobResponse.json();
        alert(
          error.detail ||
            "Ошибка постановки задачи в очередь"
        );
        return;
      }

      event.target.reset();

      await refreshAll();
    } finally {
      submitButton.disabled = false;
      submitButton.textContent =
        "Загрузить и запустить анализ";
    }
  });

refreshAll();

setInterval(refreshAll, 3000);
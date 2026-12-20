/* IINA main entry; requires the plugin API and the project's bin/stt launcher. */
const { core, menu, mpv, utils, console: log } = iina;

// Change this if the project moves. resolvePath expands ~ inside IINA.
const projectDirectory = utils.resolvePath("~/Desktop/Tools/CommandLineTools/stt");
const executable = projectDirectory + "/bin/stt";
const engine = "auto"; // auto | sensevoice | qwen
const language = "auto"; // auto | zh | en
const subtitleFormat = "srt"; // srt | ass
let busy = false;

function localMediaPath() {
  // mpv's path is a filesystem path, so preserve spaces, %, # and Unicode.
  // IINA opens local files with absolute paths. Reject URLs and relative paths.
  const path = mpv.getString("path");
  if (typeof path === "string" && path.charAt(0) === "/") return path;
  return null;
}

async function generateSubtitles() {
  if (busy) {
    core.osd("STT is already running for this window.");
    return;
  }
  const input = localMediaPath();
  if (!input) {
    core.osd("Open a local audio or video file first.");
    return;
  }
  if (!utils.fileInPath(executable)) {
    core.osd("STT launcher not found. Check the plugin's projectDirectory.");
    return;
  }

  busy = true;
  try {
    // @data is persistent and writable even if the media folder is read-only.
    const job = "stt-" + Date.now() + "-" + Math.random().toString(36).slice(2);
    const subtitle = utils.resolvePath("@data/" + job + "." + subtitleFormat);
    const args = [
      input, "--engine", engine, "--lang", language, "--format", "json",
      "--subtitle-output", subtitle
    ];
    core.osd("Generating speech subtitles...");

    // Pass arguments separately. No shell, quoting, or command interpolation.
    const result = await utils.exec(executable, args, projectDirectory);
    let response;
    try {
      response = JSON.parse(result.stdout);
    } catch (_) {
      throw new Error("STT returned invalid JSON (exit " + result.status + "). " +
        result.stderr.slice(-1500));
    }
    if (result.status !== 0 || response.ok !== true) {
      const error = response.error;
      throw new Error(error && error.message ? error.message :
        "STT failed (exit " + result.status + "). " + result.stderr.slice(-1500));
    }
    if (response.schema_version !== 1 || !response.artifacts ||
        response.artifacts.subtitle !== subtitle) {
      throw new Error("Unexpected STT response schema or subtitle path.");
    }
    if (localMediaPath() !== input) {
      log.log("STT finished after the media changed; subtitle saved at " + subtitle);
      core.osd("Subtitles saved; the current media has changed.");
      return;
    }
    core.subtitle.loadTrack(subtitle);
    core.osd("Speech subtitles loaded (" + response.engine + ").");
  } catch (error) {
    log.error(String(error));
    core.osd("STT failed. See Plugin > Developer Tool for details.");
  } finally {
    busy = false;
  }
}

menu.addItem(menu.item("Generate speech subtitles", () => {
  generateSubtitles();
}));
menu.addItem(menu.item("Show generated subtitle files", () => {
  utils.open(utils.resolvePath("@data"));
}));

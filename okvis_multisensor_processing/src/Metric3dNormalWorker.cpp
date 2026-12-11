/**
 * OKVIS2-wheel - Metric3D ground normal integration (external worker)
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <okvis/Metric3dNormalWorker.hpp>

#include <cerrno>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <system_error>
#include <vector>
#include <sstream>

#include <glog/logging.h>

#include <sys/select.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace okvis {

struct Metric3dNormalWorker::Proc {
  pid_t pid = -1;
  int stdin_fd = -1;
  int stdout_fd = -1;
  FILE* in = nullptr;   // write to child stdin
  FILE* out = nullptr;  // read from child stdout
  std::mutex io_mutex;
};

static bool splitTokens(const std::string& line, std::vector<std::string>& toks) {
  toks.clear();
  std::istringstream iss(line);
  std::string s;
  while (iss >> s) {
    toks.push_back(s);
  }
  return !toks.empty();
}

static bool waitForReadable(const int fd, double timeoutSec, int* selectError = nullptr) {
  if (selectError) {
    *selectError = 0;
  }
  if (fd < 0) {
    return false;
  }
  if (timeoutSec < 0.0) {
    timeoutSec = 0.0;
  }

  while (true) {
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(fd, &rfds);

    const long sec = static_cast<long>(timeoutSec);
    const long usec = static_cast<long>((timeoutSec - static_cast<double>(sec)) * 1.0e6);
    struct timeval tv;
    tv.tv_sec = sec;
    tv.tv_usec = usec < 0 ? 0 : usec;

    const int ret = ::select(fd + 1, &rfds, nullptr, nullptr, &tv);
    if (ret > 0) {
      return true;
    }
    if (ret == 0) {
      return false;
    }
    if (errno == EINTR) {
      continue;
    }
    if (selectError) {
      *selectError = errno;
    }
    return false;
  }
}

Metric3dNormalWorker::Metric3dNormalWorker(const GroundNormalParameters& params) : params_(params) {}

Metric3dNormalWorker::~Metric3dNormalWorker() { stop(); }

bool Metric3dNormalWorker::start() {
  if (!params_.use) {
    return true;
  }
  if (running_) {
    return true;
  }
  if (params_.worker_script.empty()) {
    LOG(ERROR) << "[Metric3D] worker_script is empty; cannot start worker.";
    return false;
  }

  proc_.reset(new Proc());
  auto cleanupProc = [&](const bool sendQuit) {
    if (!proc_) {
      return;
    }
    if (sendQuit && proc_->in) {
      std::fprintf(proc_->in, "QUIT\n");
      std::fflush(proc_->in);
    }
    if (proc_->pid > 0) {
      ::kill(proc_->pid, SIGTERM);
      int status = 0;
      (void)::waitpid(proc_->pid, &status, 0);
      proc_->pid = -1;
    }
    if (proc_->in) {
      ::fclose(proc_->in);
      proc_->in = nullptr;
    } else if (proc_->stdin_fd >= 0) {
      ::close(proc_->stdin_fd);
    }
    proc_->stdin_fd = -1;
    if (proc_->out) {
      ::fclose(proc_->out);
      proc_->out = nullptr;
    } else if (proc_->stdout_fd >= 0) {
      ::close(proc_->stdout_fd);
    }
    proc_->stdout_fd = -1;
    proc_.reset();
  };

  int in_pipe[2];
  int out_pipe[2];
  if (pipe(in_pipe) != 0) {
    LOG(ERROR) << "[Metric3D] pipe() failed: " << std::strerror(errno);
    proc_.reset();
    return false;
  }
  if (pipe(out_pipe) != 0) {
    LOG(ERROR) << "[Metric3D] pipe() failed: " << std::strerror(errno);
    close(in_pipe[0]);
    close(in_pipe[1]);
    proc_.reset();
    return false;
  }

  const pid_t pid = fork();
  if (pid == -1) {
    LOG(ERROR) << "[Metric3D] fork() failed: " << std::strerror(errno);
    close(in_pipe[0]); close(in_pipe[1]);
    close(out_pipe[0]); close(out_pipe[1]);
    proc_.reset();
    return false;
  }

  if (pid == 0) {
    // Child: connect stdin/stdout.
    ::dup2(in_pipe[0], STDIN_FILENO);
    ::dup2(out_pipe[1], STDOUT_FILENO);
    // IMPORTANT: keep STDERR separate from STDOUT (STDOUT is protocol only).

    ::close(in_pipe[0]);
    ::close(in_pipe[1]);
    ::close(out_pipe[0]);
    ::close(out_pipe[1]);

    // Build argv.
    std::vector<std::string> args;
    args.emplace_back(params_.python_executable);
    args.emplace_back(params_.worker_script);
    args.emplace_back("--metric3d_root"); args.emplace_back(params_.metric3d_root);
    args.emplace_back("--cfg_file"); args.emplace_back(params_.metric3d_cfg_file);
    args.emplace_back("--ckpt_file"); args.emplace_back(params_.metric3d_ckpt_file);
    args.emplace_back("--backend"); args.emplace_back(std::string("trt"));
    args.emplace_back("--trt_engine_file"); args.emplace_back(params_.metric3d_trt_engine_file);
    args.emplace_back("--device"); args.emplace_back(std::string("cuda"));
    args.emplace_back("--input_h"); args.emplace_back(std::to_string(params_.metric3d_input_h));
    args.emplace_back("--input_w"); args.emplace_back(std::to_string(params_.metric3d_input_w));
    args.emplace_back("--depth_max_m"); args.emplace_back(std::to_string(okvis::wolf_runtime::kGroundNormalMetric3DDepthMaxM));

    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (auto& a : args) {
      argv.push_back(const_cast<char*>(a.c_str()));
    }
    argv.push_back(nullptr);
    ::execvp(argv[0], argv.data());
    std::fprintf(stderr, "[Metric3D] execvp failed: %s\n", std::strerror(errno));
    std::fflush(stderr);
    _exit(127);
  }

  // Parent.
  proc_->pid = pid;
  proc_->stdin_fd = in_pipe[1];
  proc_->stdout_fd = out_pipe[0];
  ::close(in_pipe[0]);
  ::close(out_pipe[1]);

  proc_->in = ::fdopen(proc_->stdin_fd, "w");
  proc_->out = ::fdopen(proc_->stdout_fd, "r");
  if (!proc_->in || !proc_->out) {
    LOG(ERROR) << "[Metric3D] fdopen failed.";
    cleanupProc(false);
    return false;
  }
  ::setvbuf(proc_->in, nullptr, _IOLBF, 0);
  ::setvbuf(proc_->out, nullptr, _IOLBF, 0);

  {
    const double timeoutSec =
        okvis::wolf_runtime::kGroundNormalMetric3DWorkerReadyTimeoutSec;
    const auto tStart = std::chrono::steady_clock::now();
    bool gotReady = false;
    std::string readyLine;
    int skipped = 0;

    while (true) {
      const double elapsedSec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
      const double remainingSec = timeoutSec - elapsedSec;
      if (remainingSec <= 0.0) {
        break;
      }
      int selectErr = 0;
      if (!waitForReadable(proc_->stdout_fd, remainingSec, &selectErr)) {
        if (selectErr != 0) {
          LOG(ERROR) << "[Metric3D] READY wait failed with select() error: "
                     << std::strerror(selectErr);
        }
        break;
      }

      char buf[8192];
      if (!std::fgets(buf, sizeof(buf), proc_->out)) {
        LOG(ERROR) << "[Metric3D] worker closed stdout before READY.";
        break;
      }
      readyLine = std::string(buf);
      while (!readyLine.empty() &&
             (readyLine.back() == '\n' || readyLine.back() == '\r')) {
        readyLine.pop_back();
      }
      if (readyLine.rfind("READY", 0) == 0) {
        gotReady = true;
        break;
      }
      ++skipped;
      if (skipped <= 3) {
        LOG(WARNING) << "[Metric3D] waiting for READY, skipping stdout: " << readyLine;
      }
      if (skipped > 200) {
        LOG(ERROR) << "[Metric3D] too many non-protocol lines before READY.";
        break;
      }
    }

    if (!gotReady) {
      LOG(ERROR) << "[Metric3D] READY handshake timed out after "
                 << timeoutSec << " s.";
      cleanupProc(false);
      return false;
    }
    {
      LOG(INFO) << "[Metric3D] " << readyLine;
    }
  }

  running_ = true;
  thread_ = std::thread(&Metric3dNormalWorker::loop, this);
  {
    LOG(INFO) << "[Metric3D] Worker started (pid=" << proc_->pid << ")";
  }
  return true;
}

void Metric3dNormalWorker::stop() {
  const bool wasRunning = running_.exchange(false);
  if (wasRunning) {
    requests_.Shutdown();
  }

  if (thread_.joinable()) {
    thread_.join();
  }

  if (proc_) {
    if (proc_->in) {
      std::fprintf(proc_->in, "QUIT\n");
      std::fflush(proc_->in);
    }
    if (proc_->pid > 0) {
      ::kill(proc_->pid, SIGTERM);
      int status = 0;
      (void)::waitpid(proc_->pid, &status, 0);
      proc_->pid = -1;
    }
    if (proc_->in) {
      ::fclose(proc_->in);
      proc_->in = nullptr;
    } else if (proc_->stdin_fd >= 0) {
      ::close(proc_->stdin_fd);
    }
    proc_->stdin_fd = -1;
    if (proc_->out) {
      ::fclose(proc_->out);
      proc_->out = nullptr;
    } else if (proc_->stdout_fd >= 0) {
      ::close(proc_->stdout_fd);
    }
    proc_->stdout_fd = -1;
    proc_.reset();
  }
}

void Metric3dNormalWorker::enqueue(const Request& req) {
  if (!params_.use) {
    return;
  }
  requests_.Push(req);
}

bool Metric3dNormalWorker::tryPopResult(Result& out) {
  return results_.PopNonBlocking(&out);
}

size_t Metric3dNormalWorker::pendingRequestCount() const {
  return requests_.Size();
}

size_t Metric3dNormalWorker::pendingResultCount() const {
  return results_.Size();
}

void Metric3dNormalWorker::loop() {
  while (running_) {
    Request req;
    if (!requests_.Pop(&req)) {
      break;  // shutdown
    }
    const std::string imagePath = req.imagePath;
    if (!proc_ || !proc_->in || !proc_->out) {
      if (!imagePath.empty()) {
        std::error_code ec;
        std::filesystem::remove(imagePath, ec);
      }
      continue;
    }

    Result res;
    res.poseId = req.poseId;
    res.stamp_ns = req.stamp_ns;

    {
      std::lock_guard<std::mutex> lk(proc_->io_mutex);
      std::fprintf(proc_->in,
                   "REQ %lu %lu %s %.9f %.9f %.9f %.9f %.9f %.9f %.9f %.9f\n",
                   static_cast<unsigned long>(req.poseId.value()),
                   static_cast<unsigned long>(req.stamp_ns),
                   req.imagePath.c_str(),
                   req.roi_x0_ratio, req.roi_y0_ratio, req.roi_x1_ratio, req.roi_y1_ratio,
                   req.fx, req.fy, req.cx, req.cy);
      std::fflush(proc_->in);

      char buf[8192];
      std::string line;
      int skipped = 0;
      while (true) {
        if (!std::fgets(buf, sizeof(buf), proc_->out)) {
          LOG(ERROR) << "[Metric3D] failed to read response from worker.";
          res.ok = false;
          results_.Push(res);
          goto next_request;
        }
        line = std::string(buf);
        if (line.rfind("RES ", 0) == 0) {
          break;
        }
        skipped++;
        if (skipped <= 3) {
          LOG(WARNING) << "[Metric3D] skipping non-protocol stdout: " << line;
        }
        if (skipped > 200) {
          LOG(ERROR) << "[Metric3D] too many non-protocol stdout lines; giving up on this request.";
          res.ok = false;
          results_.Push(res);
          goto next_request;
        }
      }

      // Current workers emit 11 fields for success (including the raw map path),
      // or 10 fields for failure. Patch statistics are computed in C++.
      try {
        std::vector<std::string> toks;
        if(!splitTokens(line, toks) || toks.size() < 4 || toks[0] != "RES") {
          throw std::runtime_error("invalid response header");
        }
        const auto unsignedField = [&](size_t i) {
          if(toks[i].empty() || toks[i].find_first_not_of("0123456789") != std::string::npos) {
            throw std::runtime_error("invalid unsigned response field");
          }
          return std::stoull(toks[i]);
        };
        if(unsignedField(1) != req.poseId.value() || unsignedField(2) != req.stamp_ns) {
          throw std::runtime_error("response does not match the pending request");
        }
        if(toks[3] == "0") {
          if(toks.size() != 10) throw std::runtime_error("invalid failure response length");
          res.ok = false;
        } else if(toks[3] == "1") {
          if(toks.size() != 11) throw std::runtime_error("success requires a raw map path");
          const auto number = [&](size_t i) {
            size_t used = 0;
            const double value = std::stod(toks[i], &used);
            if(used != toks[i].size() || !std::isfinite(value)) {
              throw std::runtime_error("invalid numeric response field");
            }
            return value;
          };
          res.n_C = Eigen::Vector3d(number(4), number(5), number(6));
          const double nn = res.n_C.norm();
          if(!std::isfinite(nn) || nn <= 1e-9) throw std::runtime_error("invalid response normal");
          res.n_C /= nn;
          res.mean_conf = number(7);
          size_t used = 0;
          res.pixel_count = std::stoi(toks[8], &used);
          if(used != toks[8].size() || res.pixel_count < 0) {
            throw std::runtime_error("invalid response pixel count");
          }
          res.total_ms = number(9);
          res.raw_map_path = toks[10];
          res.ok = true;
        } else {
          throw std::runtime_error("invalid response success flag");
        }
      } catch(const std::exception& error) {
        LOG(WARNING) << "[Metric3D] rejected response: " << error.what();
        res.ok = false;
        res.raw_map_path.clear();
      }
    }

    results_.Push(res);
  next_request:
    if (!imagePath.empty()) {
      std::error_code ec;
      const bool removed = std::filesystem::remove(imagePath, ec);
      if (ec && ec != std::errc::no_such_file_or_directory) {
        {
          LOG(WARNING) << "[Metric3D] failed to remove temp image " << imagePath
                       << ": " << ec.message();
        }
      } else if (!removed) {
        // no-op: file may already be absent (e.g., external cleanup)
      }
    }
    continue;
  }
}

}  // namespace okvis

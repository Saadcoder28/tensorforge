// The Python module tensorforge._core.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "tensorforge/chat.h"
#include "tensorforge/engine.h"
#include "tensorforge/error.h"
#include "tensorforge/make_backend.h"
#include "tensorforge/tokenizer.h"

namespace py = pybind11;

namespace tensorforge {
namespace {

// A prompt is text or token ids.
using Prompt = std::variant<std::string, std::vector<TokenId>>;

// What the engine has produced for one request. Guarded by Runtime::mutex.
struct Progress {
  std::vector<TokenId> tokens;
  std::optional<GenerationResult> result;
};

// The model and its engine. Python threads that generate at the same time take turns to run
// iterations, and each iteration advances the requests of all of them.
struct Runtime {
  Runtime(const std::filesystem::path& directory, const std::string& device, int threads,
          std::int64_t cache_tokens, std::int64_t max_running, bool prefix_cache,
          const std::string& weights)
      : backend(make_backend(device, threads)),
        tokenizer(directory / "tokenizer.json"),
        model(LlamaModel::load(directory, *backend, parse_weight_format(weights))),
        // A fixed token budget never consults the predictions, so their values do not matter.
        latency({std::string(backend->variants(Op::kLinear).front())}, {1, 2}, {0, 1},
                [](std::size_t, const sched::Load&) { return 1.0; }),
        engine(model, latency, [&] {
          EngineOptions options;
          options.cache_blocks = cache_tokens / options.block_tokens;
          options.max_running = max_running;
          options.prefix_cache = prefix_cache;
          return options;
        }()) {}

  // Runs one iteration for all requests. Hold the mutex, but not Python's lock.
  void step() { check(engine.step(), "the engine is idle but a request is not finished"); }

  std::unique_ptr<Backend> backend;
  Tokenizer tokenizer;
  LlamaModel model;
  sched::LatencyTable latency;
  std::mutex mutex;
  Engine engine;
};

// A request in the engine. Cancels it when destroyed, for example when a Python loop over a stream
// ends early.
class Request {
 public:
  // Hold the mutex, but not Python's lock.
  Request(std::shared_ptr<Runtime> runtime, const std::vector<TokenId>& prompt,
          const GenerationOptions& options)
      : runtime_(std::move(runtime)), progress_(std::make_shared<Progress>()) {
    while (!id_) {
      EngineRequest request;
      request.prompt = prompt;
      request.options = options;
      request.on_token = [progress = progress_](TokenId token) {
        progress->tokens.push_back(token);
        return true;
      };
      request.on_finish = [progress = progress_](const GenerationResult& result) {
        progress->result = result;
      };
      id_ = runtime_->engine.submit(std::move(request));
      if (!id_) runtime_->step();  // The queue is full. Work makes room.
    }
  }
  ~Request() {
    if (id_) runtime_->engine.cancel(*id_);  // Ignored if the request is finished.
  }
  Request(const Request&) = delete;
  Request& operator=(const Request&) = delete;

  Progress& progress() const { return *progress_; }

 private:
  std::shared_ptr<Runtime> runtime_;
  std::shared_ptr<Progress> progress_;
  std::optional<Engine::RequestId> id_;
};

// Lets Ctrl+C interrupt long work. Call without Python's lock and without the mutex.
void check_signals() {
  const py::gil_scoped_acquire python;
  if (PyErr_CheckSignals() != 0) throw py::error_already_set();
}

struct Completion {
  std::string text;
  GenerationResult result;
  std::int64_t prompt_tokens;
};

// Iterates over the text of one request, as it becomes available.
class TextStream {
 public:
  TextStream(std::shared_ptr<Runtime> runtime, std::vector<TokenId> prompt,
             const GenerationOptions& options)
      : runtime_(std::move(runtime)), decoder_(runtime_->tokenizer) {
    const py::gil_scoped_release release;
    const std::lock_guard lock(runtime_->mutex);
    request_ = std::make_unique<Request>(runtime_, prompt, options);
  }

  py::str next() {
    std::string text;
    {
      const py::gil_scoped_release release;
      for (bool finished = false; text.empty() && !finished;) {
        {
          const std::lock_guard lock(runtime_->mutex);
          Progress& progress = request_->progress();
          if (progress.tokens.empty() && !progress.result) runtime_->step();
          for (TokenId token : std::exchange(progress.tokens, {})) text += decoder_.push(token);
          finished = progress.result.has_value();
          if (finished) text += decoder_.finish();
        }
        check_signals();
      }
    }
    if (text.empty()) throw py::stop_iteration();
    return to_python(text);
  }

  // Generated text can end in the middle of a character, and Python strings cannot hold that.
  static py::str to_python(const std::string& text) {
    PyObject* decoded =
        PyUnicode_DecodeUTF8(text.data(), static_cast<Py_ssize_t>(text.size()), "replace");
    if (decoded == nullptr) throw py::error_already_set();
    return py::reinterpret_steal<py::str>(decoded);
  }

 private:
  std::shared_ptr<Runtime> runtime_;
  StreamDecoder decoder_;  // Guarded by the mutex, in case several threads share the stream.
  std::unique_ptr<Request> request_;
};

GenerationOptions make_options(std::int64_t max_tokens, float temperature, std::int32_t top_k,
                               float top_p, std::uint64_t seed,
                               const std::vector<TokenId>& stop_tokens, bool ignore_eos) {
  GenerationOptions options;
  options.max_new_tokens = max_tokens;
  options.sampling = {temperature, top_k, top_p, seed};
  options.stop_tokens = stop_tokens;
  options.ignore_eos = ignore_eos;
  return options;
}

class LLM {
 public:
  LLM(const std::filesystem::path& directory, const std::string& device, int threads,
      std::int64_t cache_tokens, std::int64_t max_running, bool prefix_cache,
      const std::string& weights)
      : runtime_(std::make_shared<Runtime>(directory, device, threads, cache_tokens, max_running,
                                           prefix_cache, weights)) {}

  std::vector<TokenId> encode(const std::string& text) const {
    return runtime_->tokenizer.encode(text, ControlTokens::kAsText);
  }
  py::str decode(const std::vector<TokenId>& tokens) const {
    for (TokenId token : tokens) {
      check(token >= 0 && token < runtime_->tokenizer.vocab_size(), "token id out of range");
    }
    return TextStream::to_python(runtime_->tokenizer.decode(tokens));
  }
  std::pair<std::vector<TokenId>, TokenId> chat_prompt(
      const std::vector<std::pair<std::string, std::string>>& messages) const {
    std::vector<ChatMessage> list;
    for (const auto& [role, content] : messages) list.push_back({role, content});
    ChatPrompt prompt = chatml_prompt(runtime_->tokenizer, list);
    return {std::move(prompt.tokens), prompt.end_of_turn};
  }

  std::vector<Completion> generate(const std::vector<Prompt>& prompts,
                                   const GenerationOptions& options) const {
    std::vector<std::unique_ptr<Request>> requests;
    std::vector<Completion> completions;
    const py::gil_scoped_release release;
    for (const Prompt& prompt : prompts) {
      const std::vector<TokenId> tokens = to_tokens(prompt);
      {
        const std::lock_guard lock(runtime_->mutex);
        requests.push_back(std::make_unique<Request>(runtime_, tokens, options));
      }
      completions.push_back({{}, {}, static_cast<std::int64_t>(tokens.size())});
      check_signals();
    }
    for (std::size_t i = 0; i < requests.size(); ++i) {
      Progress& progress = requests[i]->progress();
      for (bool finished = false; !finished;) {
        {
          const std::lock_guard lock(runtime_->mutex);
          if (!progress.result) runtime_->step();
          finished = progress.result.has_value();
        }
        check_signals();
      }
      completions[i].result = *progress.result;
      completions[i].text = runtime_->tokenizer.decode(progress.result->tokens);
    }
    return completions;
  }

  std::unique_ptr<TextStream> stream(const Prompt& prompt, const GenerationOptions& options) const {
    return std::make_unique<TextStream>(runtime_, to_tokens(prompt), options);
  }

 private:
  std::vector<TokenId> to_tokens(const Prompt& prompt) const {
    if (const auto* text = std::get_if<std::string>(&prompt)) return encode(*text);
    return std::get<std::vector<TokenId>>(prompt);
  }

  std::shared_ptr<Runtime> runtime_;  // Shared with streams, which may outlive this object.
};

}  // namespace
}  // namespace tensorforge

PYBIND11_MODULE(_core, module) {
  using namespace tensorforge;
  py::register_exception<Error>(module, "Error", PyExc_ValueError);

  py::class_<GenerationOptions>(module, "Options").def(py::init(&make_options));

  py::class_<Completion>(module, "Completion")
      .def_property_readonly("text",
                             [](const Completion& c) { return TextStream::to_python(c.text); })
      .def_property_readonly("tokens", [](const Completion& c) { return c.result.tokens; })
      .def_property_readonly("finish_reason",
                             [](const Completion& c) {
                               return c.result.finish_reason == FinishReason::kStopToken ? "stop"
                                                                                         : "length";
                             })
      .def_readonly("prompt_tokens", &Completion::prompt_tokens)
      .def_property_readonly("cached_prompt_tokens",
                             [](const Completion& c) { return c.result.cached_prompt_tokens; })
      .def_property_readonly("time_to_first_token", [](const Completion& c) {
        return c.result.time_to_first_token.count();
      });

  py::class_<TextStream>(module, "TextStream")
      .def("__iter__", [](py::object self) { return self; })
      .def("__next__", &TextStream::next);

  py::class_<LLM>(module, "LLM")
      .def(py::init<const std::filesystem::path&, const std::string&, int, std::int64_t,
                    std::int64_t, bool, const std::string&>())
      .def("encode", &LLM::encode)
      .def("decode", &LLM::decode)
      .def("chat_prompt", &LLM::chat_prompt)
      .def("generate", &LLM::generate)
      .def("stream", &LLM::stream);
}

import os

from conan import ConanFile
from conan.tools.build import check_min_cppstd
from conan.tools.cmake import CMake, CMakeDeps, CMakeToolchain, cmake_layout
from conan.tools.files import get, save


class OrtKIConan(ConanFile):
    name = "ortki"
    version = "0.0.4"
    homepage = "https://github.com/kendryte/OrtKI"
    license = "Apache-2.0"
    description = "ONNX Runtime kernel interface used by nncase kernel tests"
    settings = "os", "compiler", "build_type", "arch"
    options = {"shared": [True, False], "fPIC": [True, False]}
    default_options = {"shared": False, "fPIC": True}
    commit = "4678c502fb1020f6ee0322d69ffcef2b5bc5b652"
    sha256 = "bb2eb341f4236a29795ca20a43228e16e5f8d182bb6f29381eab62135ed37c4b"
    # same source as the ConanCenter onnxruntime/1.18.1 package
    ort_url = "https://github.com/microsoft/onnxruntime/archive/refs/tags/v1.18.1.tar.gz"
    ort_sha256 = "480ff5d2450ff18d02db48908c9c0c6a602993942cb47866b8effe32d0469a2c"

    def config_options(self):
        if self.settings.os == "Windows":
            del self.options.fPIC

    def configure(self):
        if self.options.shared:
            self.options.rm_safe("fPIC")
        # onnxruntime only uses boost headers; building boost libs fails when cross compiling
        self.options["boost"].header_only = True

    def requirements(self):
        self.requires("onnxruntime/1.18.1")
        # header-only dependencies of onnxruntime used by its internal headers; conan skips
        # them for consumers of a static onnxruntime unless they are required directly
        for ref in ("boost/1.83.0", "date/3.0.1", "eigen/3.4.0", "ms-gsl/4.0.0", "safeint/3.0.28",
                    "nlohmann_json/3.11.3"):
            self.requires(ref)
        if self.settings.arch == "riscv64":
            # cpuinfo < cci.20250110 includes <sys/hwprobe.h>, which needs glibc >= 2.40
            self.requires("cpuinfo/cci.20250110", override=True)

    def validate(self):
        check_min_cppstd(self, 17)

    def layout(self):
        cmake_layout(self, src_folder="src")

    def source(self):
        get(self, f"{self.homepage}/archive/{self.commit}.tar.gz", sha256=self.sha256, strip_root=True)
        # ortki uses onnxruntime internal headers, which the onnxruntime package does not install
        get(self, self.ort_url, sha256=self.ort_sha256, strip_root=True, destination="onnxruntime",
            pattern="*.h")

    def generate(self):
        tc = CMakeToolchain(self)
        tc.variables["BUILD_SHARED_LIBS"] = self.options.shared

        # Compile the internal headers the same way the onnxruntime package was built.
        ort_src = os.path.join(self.source_folder, "onnxruntime")
        save(self, os.path.join(self.generators_folder, "ort_config", "onnxruntime_config.h"),
             '#pragma once\n#define ORT_VERSION "1.18.1"\n')
        include_dirs = [
            os.path.join(ort_src, "include", "onnxruntime"),
            os.path.join(ort_src, "include"),
            os.path.join(ort_src, "onnxruntime"),
            ort_src,
            os.path.join(self.generators_folder, "ort_config"),
        ]
        defines = ["CPUINFO_SUPPORTED", "EIGEN_MPL2_ONLY", "EIGEN_USE_THREADS", "NSYNC_ATOMIC_CPP11",
                   "ORT_ENABLE_STREAM", "PLATFORM_WINDOWS" if self.settings.os == "Windows" else "PLATFORM_POSIX"]
        # onnxruntime does not expose the headers of its own dependencies to consumers
        for dep in self.dependencies.host.values():
            cpp_info = dep.cpp_info.aggregated_components()
            include_dirs += cpp_info.includedirs
            defines += cpp_info.defines
        tc.variables["CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES"] = ";".join(
            d.replace("\\", "/") for d in dict.fromkeys(include_dirs))
        if self.settings.os == "Linux":
            # onnxruntime uses dlopen, which lives in libdl on glibc < 2.34
            tc.variables["CMAKE_CXX_STANDARD_LIBRARIES"] = "-ldl"
        for define in dict.fromkeys(defines):
            name, _, value = define.partition("=")
            tc.preprocessor_definitions[name] = value or None
        tc.generate()
        CMakeDeps(self).generate()

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()

    def package(self):
        CMake(self).install()

    def package_info(self):
        self.cpp_info.libs = ["ortki"]

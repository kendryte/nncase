from conan import ConanFile
from conan.tools.build import check_min_cppstd
from conan.tools.cmake import CMake, CMakeDeps, CMakeToolchain, cmake_layout
from conan.tools.files import get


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

    def config_options(self):
        if self.settings.os == "Windows":
            del self.options.fPIC

    def configure(self):
        if self.options.shared:
            self.options.rm_safe("fPIC")

    def requirements(self):
        self.requires("onnxruntime/1.18.1")

    def validate(self):
        check_min_cppstd(self, 17)

    def layout(self):
        cmake_layout(self, src_folder="src")

    def source(self):
        get(self, f"{self.homepage}/archive/{self.commit}.tar.gz", sha256=self.sha256, strip_root=True)

    def generate(self):
        tc = CMakeToolchain(self)
        tc.variables["BUILD_SHARED_LIBS"] = self.options.shared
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

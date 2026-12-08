import os

from conan import ConanFile
from conan.errors import ConanInvalidConfiguration
from conan.tools.files import copy, get


class NetHostConan(ConanFile):
    name = "nethost"
    version = "8.0.8"
    homepage = "https://github.com/dotnet/runtime"
    license = "MIT"
    description = ".NET native host library from Microsoft's official NuGet feed"
    settings = "os", "arch"
    options = {"shared": [True, False]}
    default_options = {"shared": False}
    package_sha256 = {
        "win-x86": "343186d2266dc572c0ad36f70c417510b4f79c73534f9a205ea1b4d3eef47fdb",
        "win-x64": "a235c4297d4ec1ea40c7ad6c78200f876ed4013cc64ec13a55e9d3d3ad483a65",
        "win-arm64": "ff59d04feded8659007906dfb086a4b83fbfa19b2af4a788d2f0a0085b9b38ef",
        "linux-x64": "2ecdbe8dc0c2e055bdccef353b624fe81b4a79ace1c9d58489704f83f189b1fc",
        "linux-arm64": "19195dcc71365d725d47aa8075cc602dc5d933580da221ac7c9834339aa7951e",
        "osx-x64": "6c6ff2c513fcb8d1e309c66448e96a4aa81621eb2ec30f22aefb52b02f2321f1",
        "osx-arm64": "3b9f55ea9ce2733eca5b0532fb9a81de70304b1851b0cf47a02ab6b889da6876",
    }

    def _rid(self):
        os_names = {"Windows": "win", "Linux": "linux", "Macos": "osx"}
        arch_names = {"x86": "x86", "x86_64": "x64", "armv8": "arm64"}
        try:
            return f"{os_names[str(self.settings.os)]}-{arch_names[str(self.settings.arch)]}"
        except KeyError as exc:
            raise ConanInvalidConfiguration(
                f"nethost does not support {self.settings.os}/{self.settings.arch}"
            ) from exc

    def build(self):
        rid = self._rid()
        get(
            self,
            f"https://www.nuget.org/api/v2/package/"
            f"runtime.{rid}.Microsoft.NETCore.DotNetAppHost/{self.version}",
            sha256=self.package_sha256[rid],
        )

    def package(self):
        native_dir = os.path.join(self.build_folder, "runtimes", self._rid(), "native")
        copy(self, "*.h", src=native_dir, dst=os.path.join(self.package_folder, "include"))
        if self.options.shared:
            copy(self, "nethost.dll", src=native_dir, dst=os.path.join(self.package_folder, "bin"))
            copy(self, "nethost.lib", src=native_dir, dst=os.path.join(self.package_folder, "lib"))
            copy(self, "libnethost.so", src=native_dir, dst=os.path.join(self.package_folder, "lib"))
            copy(self, "libnethost.dylib", src=native_dir, dst=os.path.join(self.package_folder, "lib"))
        else:
            copy(self, "libnethost.lib", src=native_dir, dst=os.path.join(self.package_folder, "lib"))
            copy(self, "libnethost.a", src=native_dir, dst=os.path.join(self.package_folder, "lib"))

    def package_info(self):
        if self.settings.os == "Windows" and not self.options.shared:
            self.cpp_info.libs = ["libnethost"]
        else:
            self.cpp_info.libs = ["nethost"]
        if not self.options.shared:
            self.cpp_info.defines.append("NETHOST_USE_AS_STATIC")

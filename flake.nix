{
  description = "FlyWire plays Geometry Dash dev environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config = {
            allowUnfree = true;
          };
        };
      in
      {
        devShells.default = pkgs.mkShell {
          packages = [
            (pkgs.python3.withPackages (ps: with ps; [
              msgpack
              numpy
              torch
              networkx
              scipy
              pandas
              pyarrow
            ]))
          ];

          shellHook = ''
            export PYTHONUNBUFFERED=1
          '';
        };
      });
}

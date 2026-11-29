@echo off
rem Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
rem The Linux CI check in WSL on this worktree's last commit (uncommitted changes are not included):
rem   tools\local_ci_linux.cmd [options of tools/local_ci_linux.sh]
rem Exports HEAD with git archive, unpacks it in WSL at ~/lithocam_ci/src (replaced each time) and runs
rem tools/local_ci_linux.sh there at nice 19. The venv, the build and the junit files stay in ~/lithocam_ci.
rem LITHOCAM_WSL_DISTRO names the WSL distribution (default Ubuntu-22.04). LITHOCAM_LOCK (the Windows path of a
rem benchmark lock) and LITHOCAM_BLACKOUT_START / LITHOCAM_BLACKOUT_END are passed on when set; none has a default.
setlocal
set "WT=%~dp0.."
if "%LITHOCAM_WSL_DISTRO%"=="" set "LITHOCAM_WSL_DISTRO=Ubuntu-22.04"
rem a path without spaces or short (8.3) names, so the WSL command line stays simple
set "TAR=%PUBLIC%\lithocam_ci_src.tar"
git -C "%WT%" archive --format=tar -o "%TAR%" HEAD || exit /b 2
for /f "delims=" %%i in ('git -C "%WT%" log --oneline -1') do set "LITHOCAM_CI_HEAD=%%i"
for /f "delims=" %%i in ('git -C "%WT%" rev-parse --abbrev-ref HEAD') do set "LITHOCAM_CI_BRANCH=%%i"
set "WSLENV=LITHOCAM_CI_HEAD:LITHOCAM_CI_BRANCH:LITHOCAM_LOCK/p:LITHOCAM_BLACKOUT_START:LITHOCAM_BLACKOUT_END"
wsl -d %LITHOCAM_WSL_DISTRO% -- bash -c "rm -rf ~/lithocam_ci/src && mkdir -p ~/lithocam_ci/src && tar -xf $(wslpath %TAR:\=/%) -C ~/lithocam_ci/src && cd ~/lithocam_ci/src && nice -n 19 bash tools/local_ci_linux.sh %*"
exit /b %ERRORLEVEL%

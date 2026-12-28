MAKEFLAGS    += --silent

OLD_PROGRAM  ?= mince
PROGRAM      ?= mce
SOURCE       ?= mce
CONTAIN_PROGRAM ?= mcec
CONTAIN_SOURCE  ?= mcec
PYTHON       ?= python3
SUDO         ?= sudo

USER_PREFIX  := $(HOME)/.local
USER_DIR     := $(USER_PREFIX)/share/$(OLD_PROGRAM)
USER_BIN     := $(USER_PREFIX)/bin
USER_LAUNCH  := $(USER_BIN)/$(PROGRAM)
USER_CONTAIN_LAUNCH := $(USER_BIN)/$(CONTAIN_PROGRAM)
USER_VENV    := $(USER_DIR)/.venv

GLOBAL_DIR   := /opt/$(OLD_PROGRAM)
GLOBAL_BIN   := /usr/local/bin
GLOBAL_LAUNCH:= $(GLOBAL_BIN)/$(PROGRAM)
GLOBAL_CONTAIN_LAUNCH := $(GLOBAL_BIN)/$(CONTAIN_PROGRAM)
GLOBAL_VENV  := $(GLOBAL_DIR)/.venv

ifeq ($(shell id -u),0)
SUDO :=
endif

# Resolve the version-specific site-packages directory with the venv's Python.
# $(1): virtualenv directory; $(2): optional privilege prefix.
define install-mcelibs
module_dir=$$($(2) "$(1)/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))'); \
$(2) mkdir -p $$module_dir; \
$(2) sh -c 'cd lib && for x in mce*.py; do install -m 644 $$x '$$module_dir'/$x; done'
endef

.PHONY: install-user uninstall-user update-user install-global uninstall-global update-global update help shell changelog

help:
	@printf '%s\n' \
	  'Targets:' \
	  '  install-user      Install mince and mince-contain to ~/.local/share/mince and ~/.local/bin' \
	  '  uninstall-user    Remove the user install' \
	  '  update-user       Refresh the user install' \
	  '  install-global    Install mince and mince-contain to /opt/mince and /usr/local/bin' \
	  '  uninstall-global  Remove the global install' \
	  '  update-global     Refresh the global install' \
	  '  install           Alias for install-user' \
	  '  update            Auto-detect and update whichever install exists' \
	  '  shell             Start a shell in the installed environment' \
	  '  changelog         Show the recent changelog'

install-user:
	@set -eu; \
	mkdir -p "$(USER_PREFIX)/share" "$(USER_BIN)"; \
	if [ -d "$(USER_DIR)" ]; then \
		echo "$(USER_DIR) already exists; reusing it"; \
	else \
		mkdir -p "$(USER_DIR)"; \
	fi; \
	cp -f "$(SOURCE)" "$(USER_DIR)/$(PROGRAM)"; \
	chmod 755 "$(USER_DIR)/$(PROGRAM)"; \
	cp -f "$(CONTAIN_SOURCE)" "$(USER_DIR)/$(CONTAIN_PROGRAM)"; \
	chmod 755 "$(USER_DIR)/$(CONTAIN_PROGRAM)"; \
	if [ ! -x "$(USER_VENV)/bin/python" ]; then \
		"$(PYTHON)" -m venv "$(USER_VENV)"; \
	fi; \
	"$(USER_VENV)/bin/python" -m pip install --disable-pip-version-check -r requirements.txt; \
	$(call install-mcelibs,$(USER_VENV)); \
	rm -f "$(USER_LAUNCH)" "$(USER_CONTAIN_LAUNCH)" "$(USER_BIN)/mince" "$(USER_BIN)/mince-contain" "$(USER_BIN)/mincec" "$(USER_DIR)/mince" "$(USER_DIR)/mince-contain"; \
	printf '%s\n' '#!/bin/sh' 'exec "$(USER_VENV)/bin/python" "$(USER_DIR)/$(PROGRAM)" "$$@"' > "$(USER_LAUNCH)"; \
	chmod 755 "$(USER_LAUNCH)"; \
	printf '%s\n' '#!/bin/sh' 'exec "$(USER_VENV)/bin/python" "$(USER_DIR)/$(CONTAIN_PROGRAM)" "$$@"' > "$(USER_CONTAIN_LAUNCH)"; \
	chmod 755 "$(USER_CONTAIN_LAUNCH)"; \
	ln -sfn "$(PROGRAM)" "$(USER_BIN)/mince"; \
	ln -sfn "$(CONTAIN_PROGRAM)" "$(USER_BIN)/mince-contain"; \
	ln -sfn "$(CONTAIN_PROGRAM)" "$(USER_BIN)/mincec"

uninstall-user:
	@rm -f "$(USER_LAUNCH)" "$(USER_CONTAIN_LAUNCH)" "$(USER_BIN)/mince" "$(USER_BIN)/mince-contain" "$(USER_BIN)/mincec"; \
	rm -rf "$(USER_DIR)"; \
	rm -rf "$(HOME)/.local/state/$(PROGRAM)"

update-user:
	@set -eu; \
	if [ ! -d "$(USER_DIR)" ]; then \
		echo "User install not found; running install-user"; \
		$(MAKE) install-user; \
	else \
		if [ -d ".git" ]; then \
			git pull; \
		fi; \
		cp -f "$(SOURCE)" "$(USER_DIR)/$(PROGRAM)"; \
		chmod 755 "$(USER_DIR)/$(PROGRAM)"; \
		cp -f "$(CONTAIN_SOURCE)" "$(USER_DIR)/$(CONTAIN_PROGRAM)"; \
		chmod 755 "$(USER_DIR)/$(CONTAIN_PROGRAM)"; \
		if [ ! -x "$(USER_VENV)/bin/python" ]; then \
			"$(PYTHON)" -m venv "$(USER_VENV)"; \
		fi; \
		"$(USER_VENV)/bin/python" -m pip install --disable-pip-version-check --upgrade -q -r requirements.txt; \
		$(call install-mcelibs,$(USER_VENV)); \
		rm -f "$(USER_LAUNCH)" "$(USER_CONTAIN_LAUNCH)" "$(USER_BIN)/mince" "$(USER_BIN)/mince-contain" "$(USER_BIN)/mincec" "$(USER_DIR)/mince" "$(USER_DIR)/mince-contain"; \
		printf '%s\n' '#!/bin/sh' 'exec "$(USER_VENV)/bin/python" "$(USER_DIR)/$(PROGRAM)" "$$@"' > "$(USER_LAUNCH)"; \
		chmod 755 "$(USER_LAUNCH)"; \
		printf '%s\n' '#!/bin/sh' 'exec "$(USER_VENV)/bin/python" "$(USER_DIR)/$(CONTAIN_PROGRAM)" "$$@"' > "$(USER_CONTAIN_LAUNCH)"; \
		chmod 755 "$(USER_CONTAIN_LAUNCH)"; \
		ln -sfn "$(PROGRAM)" "$(USER_BIN)/mince"; \
		ln -sfn "$(CONTAIN_PROGRAM)" "$(USER_BIN)/mince-contain"; \
		ln -sfn "$(CONTAIN_PROGRAM)" "$(USER_BIN)/mincec"; \
	fi

install-global:
	@set -eu; \
	$(SUDO) mkdir -p "$(GLOBAL_DIR)" "$(GLOBAL_BIN)"; \
	if [ -d "$(GLOBAL_DIR)" ]; then \
		echo "$(GLOBAL_DIR) already exists; reusing it"; \
	fi; \
	$(SUDO) cp -f "$(SOURCE)" "$(GLOBAL_DIR)/$(PROGRAM)"; \
	$(SUDO) chmod 755 "$(GLOBAL_DIR)/$(PROGRAM)"; \
	$(SUDO) cp -f "$(CONTAIN_SOURCE)" "$(GLOBAL_DIR)/$(CONTAIN_PROGRAM)"; \
	$(SUDO) chmod 755 "$(GLOBAL_DIR)/$(CONTAIN_PROGRAM)"; \
	if [ ! -x "$(GLOBAL_VENV)/bin/python" ]; then \
		$(SUDO) "$(PYTHON)" -m venv "$(GLOBAL_VENV)"; \
	fi; \
	$(SUDO) "$(GLOBAL_VENV)/bin/python" -m pip install --disable-pip-version-check -r requirements.txt; \
	$(call install-mcelibs,$(GLOBAL_VENV),$(SUDO)); \
	$(SUDO) rm -f "$(GLOBAL_LAUNCH)" "$(GLOBAL_CONTAIN_LAUNCH)" "$(GLOBAL_BIN)/mince" "$(GLOBAL_BIN)/mince-contain" "$(GLOBAL_BIN)/mincec" "$(GLOBAL_DIR)/mince" "$(GLOBAL_DIR)/mince-contain"; \
	printf '%s\n' '#!/bin/sh' 'exec "$(GLOBAL_VENV)/bin/python" "$(GLOBAL_DIR)/$(PROGRAM)" "$$@"' | $(SUDO) tee "$(GLOBAL_LAUNCH)" >/dev/null; \
	$(SUDO) chmod 755 "$(GLOBAL_LAUNCH)"; \
	printf '%s\n' '#!/bin/sh' 'exec "$(GLOBAL_VENV)/bin/python" "$(GLOBAL_DIR)/$(CONTAIN_PROGRAM)" "$$@"' | $(SUDO) tee "$(GLOBAL_CONTAIN_LAUNCH)" >/dev/null; \
	$(SUDO) chmod 755 "$(GLOBAL_CONTAIN_LAUNCH)"; \
	$(SUDO) ln -sfn "$(PROGRAM)" "$(GLOBAL_BIN)/mince"; \
	$(SUDO) ln -sfn "$(CONTAIN_PROGRAM)" "$(GLOBAL_BIN)/mince-contain"; \
	$(SUDO) ln -sfn "$(CONTAIN_PROGRAM)" "$(GLOBAL_BIN)/mincec"

uninstall-global:
	@$(SUDO) rm -f "$(GLOBAL_LAUNCH)" "$(GLOBAL_CONTAIN_LAUNCH)" "$(GLOBAL_BIN)/mince" "$(GLOBAL_BIN)/mince-contain" "$(GLOBAL_BIN)/mincec"; \
	$(SUDO) rm -rf "$(GLOBAL_DIR)"; \
	rm -rf "$(HOME)/.local/state/$(PROGRAM)"

update-global:
	@set -eu; \
	if [ ! -d "$(GLOBAL_DIR)" ]; then \
		echo "Global install not found; running install-global"; \
		$(MAKE) install-global; \
	else \
		if [ -d ".git" ]; then \
			git pull; \
		fi; \
		$(SUDO) cp -f "$(SOURCE)" "$(GLOBAL_DIR)/$(PROGRAM)"; \
		$(SUDO) chmod 755 "$(GLOBAL_DIR)/$(PROGRAM)"; \
		$(SUDO) cp -f "$(CONTAIN_SOURCE)" "$(GLOBAL_DIR)/$(CONTAIN_PROGRAM)"; \
		$(SUDO) chmod 755 "$(GLOBAL_DIR)/$(CONTAIN_PROGRAM)"; \
		if [ ! -x "$(GLOBAL_VENV)/bin/python" ]; then \
			$(SUDO) "$(PYTHON)" -m venv "$(GLOBAL_VENV)"; \
		fi; \
		$(SUDO) "$(GLOBAL_VENV)/bin/python" -m pip install --disable-pip-version-check --upgrade -q -r requirements.txt; \
		$(call install-mcelibs,$(GLOBAL_VENV),$(SUDO)); \
		$(SUDO) rm -f "$(GLOBAL_LAUNCH)" "$(GLOBAL_CONTAIN_LAUNCH)" "$(GLOBAL_BIN)/mince" "$(GLOBAL_BIN)/mince-contain" "$(GLOBAL_BIN)/mincec" "$(GLOBAL_DIR)/mince" "$(GLOBAL_DIR)/mince-contain"; \
		printf '%s\n' '#!/bin/sh' 'exec "$(GLOBAL_VENV)/bin/python" "$(GLOBAL_DIR)/$(PROGRAM)" "$$@"' | $(SUDO) tee "$(GLOBAL_LAUNCH)" >/dev/null; \
		$(SUDO) chmod 755 "$(GLOBAL_LAUNCH)"; \
		printf '%s\n' '#!/bin/sh' 'exec "$(GLOBAL_VENV)/bin/python" "$(GLOBAL_DIR)/$(CONTAIN_PROGRAM)" "$$@"' | $(SUDO) tee "$(GLOBAL_CONTAIN_LAUNCH)" >/dev/null; \
		$(SUDO) chmod 755 "$(GLOBAL_CONTAIN_LAUNCH)"; \
		$(SUDO) ln -sfn "$(PROGRAM)" "$(GLOBAL_BIN)/mince"; \
		$(SUDO) ln -sfn "$(CONTAIN_PROGRAM)" "$(GLOBAL_BIN)/mince-contain"; \
		$(SUDO) ln -sfn "$(CONTAIN_PROGRAM)" "$(GLOBAL_BIN)/mincec"; \
	fi

install: install-user

update:
	@set -eu; \
	if [ -d "$(GLOBAL_DIR)" ]; then \
		$(MAKE) update-global; \
	elif [ -d "$(USER_DIR)" ]; then \
		$(MAKE) update-user; \
	else \
		echo "No install found; run install-user or install-global"; \
		exit 1; \
	fi

shell:
	@set -eu; \
	if [ -d "$(GLOBAL_DIR)" ]; then \
		bash --init-file "$(GLOBAL_VENV)/bin/activate"; \
	elif [ -d "$(USER_DIR)" ]; then \
		bash --init-file "$(USER_VENV)/bin/activate"; \
	else \
		echo "No install found; run install-user or install-global"; \
		exit 1; \
	fi

changelog:
	@set -eu; \
	git log --oneline -n 24 --since "2 weeks ago"

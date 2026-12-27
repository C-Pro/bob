gcc --version | head -n1
g++ --version | head -n1
make --version | head -n1
cmake --version | head -n1
git --version
wget --version | head -n1
wget --version | head -n1 | grep -q 'GNU Wget'
curl --version | head -n1
python3 --version
go version
printf "#include <stdio.h>\nint main(){puts(\"c ok\");return 0;}\n" > /tmp/t.c
gcc /tmp/t.c -o /tmp/t && /tmp/t
mkdir -p /tmp/racetest && cd /tmp/racetest
printf "module racetest\ngo 1.25\n" > go.mod
printf "package racetest\nimport \"testing\"\nfunc TestOK(t *testing.T) {}\n" > main_test.go
go test -race -count=1 ./...
python3 -m venv /workspace/.venv && /workspace/.venv/bin/python -c "print(\"venv ok\")"
! touch /should-fail 2>/dev/null
echo "sandbox smoke test passed"

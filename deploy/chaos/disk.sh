#!/usr/bin/env bash
# A small disk of its own for the store, so that it can fill up, stop answering and break the way a cloud volume does.
#   sudo deploy/chaos/disk.sh make | fill | empty | stall | go | break | heal | mend | remove
# It is a real ext4 on a real block device (device mapper over a file), so the errors are the kernel's own.
set -euo pipefail
at=/mnt/distill/store image=/var/tmp/distill-store.img name=distill-store
swap() { # puts another table under the mounted file system, without letting it finish its writes first
  dmsetup suspend --nolockfs --noflush $name
  dmsetup load $name --table "$1"
  dmsetup resume $name
}
size() { echo $(($(stat -c %s $image) / 512)); }
loop() { losetup -j $image | cut -d: -f1; }
case $1 in
make)
  truncate -s 256M $image
  losetup --find $image
  dmsetup create $name --table "0 $(size) linear $(loop) 0"
  mkfs.ext4 -q -m 0 /dev/mapper/$name
  mkdir -p $at
  mount -o errors=remount-ro /dev/mapper/$name $at
  chown 65532:65532 $at
  ;;
fill) # to the last block
  dd if=/dev/zero of=$at/fill bs=1M status=none 2>/dev/null || true
  dd if=/dev/zero of=$at/fill2 bs=4k status=none 2>/dev/null || true
  ;;
empty) rm -f $at/fill $at/fill2 ;;
stall) dmsetup suspend --nolockfs --noflush $name ;; # every read and write waits, none fails
go) dmsetup resume $name ;;
break) swap "0 $(size) error" ;; # every read and write fails; ext4 then turns itself read-only
heal) swap "0 $(size) linear $(loop) 0" ;; # it answers again, and ext4 may not have noticed
mend) # what a cloud does when it attaches the volume again. Nothing may be using it
  swap "0 $(size) linear $(loop) 0"
  umount $at
  e2fsck -p /dev/mapper/$name || [ $? -lt 4 ] # 1 and 2 mean repaired
  mount -o errors=remount-ro /dev/mapper/$name $at
  ;;
remove)
  umount $at
  dmsetup remove $name
  losetup -d "$(loop)"
  rm $image
  ;;
*) echo "unknown: $1" >&2 && exit 2 ;;
esac

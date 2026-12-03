#!/bin/sh
set -eu

if [ ! -f /data/ipfs/config ]; then
  ipfs init --profile server

  ipfs config Addresses.API /ip4/0.0.0.0/tcp/5001
  ipfs config Addresses.Gateway /ip4/0.0.0.0/tcp/8080

  ipfs config --json Experimental.Libp2pStreamMounting true
  ipfs config Routing.Type --json '"dhtserver"'
fi

exec ipfs daemon --migrate=true
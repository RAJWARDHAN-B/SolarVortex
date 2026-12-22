# Tailscale SSH Quick Start

Tailscale SSH lets a Tailscale-authenticated client connect to an SSH server without
installing or distributing SSH public keys. The Linux or macOS account named in the SSH
request must already exist on the server.

Tailscale SSH requires Tailscale v1.24 or later on the server. Linux and macOS are
supported as server platforms. Clients can be Linux, macOS, Windows, or mobile. On
macOS, the server must use the open-source `tailscale` and `tailscaled` CLI variant.

## 1. Install and connect both devices

Install Tailscale on the server and client. Sign in to Tailscale on both devices.

Verify that both devices are connected:

```bash
tailscale status
tailscale ping <other-device-name-or-tailscale-ip>
```

Do not use the device's public IP address. Use its Tailscale IP (`100.x.y.z`) or its
MagicDNS name.

## 2. Configure the server

Run this on the machine that you want to SSH into:

```bash
sudo tailscale set --ssh
```

Do not require or copy SSH public keys for Tailscale SSH. The host's normal SSH service
can remain installed and available for non-Tailscale connections.

Check the Tailscale IP and hostname:

```bash
tailscale ip -4
tailscale status
```

This is the server-side equivalent of enabling Tailscale SSH. It does not create a
Linux or macOS user account.

## 3. Configure access control

Tailscale SSH needs permission in both of these policy sections:

1. Network access: the client can reach the server on TCP port `22`.
2. SSH access: the client is allowed to use Tailscale SSH for one or more existing
   server usernames.

If the tailnet policy has not been modified, the default policy usually permits the
required access. If it has custom ACLs or grants, change the policy in the Tailscale
admin console under **Access controls**.

The following legacy ACL example permits one tagged server to be reached by all
shared users and allows SSH login as `ubuntu`:

```json
{
  "acls": [
    {
      "action": "accept",
      "src": ["autogroup:shared"],
      "dst": ["tag:server:22"]
    }
  ],
  "ssh": [
    {
      "action": "accept",
      "src": ["autogroup:shared"],
      "dst": ["tag:server"],
      "users": ["ubuntu"]
    }
  ]
}
```

Before using this example, tag the server and set the allowed username to an account
that really exists on it. In an organization with an existing policy, extend the
existing ACL/grant rather than replacing it.

## Case A: server and client use the same account and tailnet

This is the simplest case.

1. Sign in to Tailscale with the same account on the server and client.
2. Run `sudo tailscale set --ssh` on the server.
3. Confirm both devices appear in `tailscale status`.
4. Use the client to connect:

```bash
tailscale ssh ubuntu@server-name
```

Replace `ubuntu` with an existing server account and `server-name` with the server's
MagicDNS name or Tailscale IP:

```bash
tailscale ssh ubuntu@100.x.y.z
```

You can also use the normal SSH client:

```bash
ssh ubuntu@server-name
# or
ssh ubuntu@100.x.y.z
```

The first Tailscale SSH connection may open a browser for identity verification,
especially if the policy uses `check` mode or the host is accessed as a high-risk
user such as `root`.

## Case B: the accounts are different

There are two ways to handle different Tailscale accounts. Choose the one that matches
the trust boundary.

### Option 1: Invite the client account to the server owner's tailnet

Use this when both accounts should participate in the same organization or network.
The tailnet admin invites the client account in the Tailscale admin console.

1. The server owner enables Tailscale SSH on the server.
2. The admin invites the client account to the server owner's tailnet.
3. The client signs in and confirms the server is visible in `tailscale status`.
4. The server-owner tailnet policy grants the client:
   - network access to the server on port `22`, and
   - Tailscale SSH access for the intended server account.

With the default policy, external invited users may not receive all of the same
permissions as members. Do not assume the default is sufficient for a custom tailnet.

The client then connects normally:

```bash
tailscale ssh ubuntu@server-name
```

### Option 2: Share only the server node with another tailnet

Use this for contractor or personal-account access to one server without inviting the
other account into the server owner's tailnet.

1. Run `sudo tailscale set --ssh` on the server.
2. In the server owner's Tailscale admin console, share that server node with the
   client's account or email address.
3. The client accepts the share invitation.
4. The server-owner tailnet policy permits `autogroup:shared` or the specific
   shared user to reach the server on port `22` and authorizes Tailscale SSH for an
   existing server username.
5. The client signs in with the other account and verifies that the server appears in
   `tailscale status`.
6. Connect with `tailscale ssh ubuntu@server-name` or the server's Tailscale IP.

A shared server is visible only to the invited recipient and cannot expose the owner's
whole tailnet. A shared machine is also not authorized to initiate connections back
to the client's tailnet unless a separate mutual-sharing policy is configured.

## Troubleshooting

```bash
# Confirm Tailscale connectivity
tailscale status
tailscale ping server-name

# Confirm the server is advertising Tailscale SSH
tailscale status

# Confirm the server username exists
id ubuntu
```

- **Permission denied:** check both the network ACL/grant and the Tailscale SSH
  policy. They are separate.
- **Host not found:** use `tailscale ip -4` for the Tailscale IP or enable/check
  MagicDNS.
- **Unknown user:** choose an account that exists on the server. Tailscale SSH does
  not create server users.
- **Cannot reach a cross-account server:** confirm the node share or tailnet
  invitation was accepted and the server appears in the client's Tailscale status.
- **Existing SSH connection hangs after enabling Tailscale SSH:** stop and reconnect
  the session using the Tailscale IP or MagicDNS name.

## References

- [Tailscale SSH documentation](https://tailscale.com/docs/features/tailscale-ssh)
- [Sharing devices across tailnets](https://tailscale.com/docs/features/sharing)
- [Tailscale ACL and SSH policy examples](https://tailscale.com/docs/reference/examples/acls)

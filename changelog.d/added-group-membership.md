- Operators can keep a group owned by one npub, with members in
  operator-defined roles, instead of rolling their own family, team or
  organization model. Set `OperatorRuntime.group_policy` and the wheel
  registers invite, accept, decline, leave, remove, dissolve, and paginated
  list tools. Membership is a kind-30080 envelope (`dpyc-group-membership`);
  `require_group_role` and `your_roles_in` are the access helpers.
  Sponsorship stays on the existing peer-grant path.

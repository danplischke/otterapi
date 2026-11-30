"""OpenAPI 3.1 documents.

3.1 and 3.2 share one set of object models (see :mod:`otterapi.openapi.v3_2.v3_2`,
which documents why); they are re-exported here so ``v3_1.Schema`` and friends
keep working. Only the root differs: :class:`OpenAPI` accepts ``3.1.x``
documents and :meth:`OpenAPI.upgrade` turns them into 3.2 ones.
"""

from __future__ import annotations

import re
from typing import Annotated

from pydantic import StringConstraints

from ..v3_2 import v3_2
from ..v3_2.v3_2 import (
    XML,
    APIKeySecurityScheme,
    AuthorizationCodeOAuthFlow,
    Callback,
    ClientCredentialsFlow,
    Components,
    Contact,
    CookieParameter,
    Discriminator,
    DocumentRoot,
    Encoding,
    Example,
    ExternalDocumentation,
    Header,
    HeaderParameter,
    HTTPSecurityScheme,
    ImplicitOAuthFlow,
    Info,
    License,
    Link,
    MediaType,
    OAuth2SecurityScheme,
    OAuthFlows,
    OpenIdConnectSecurityScheme,
    Operation,
    Parameter,
    ParameterLocation,
    ParameterStyle,
    PasswordOAuthFlow,
    PathItem,
    PathParameter,
    Paths,
    QueryParameter,
    Reference,
    RequestBody,
    Response,
    Responses,
    Schema,
    SecurityRequirement,
    SecurityScheme,
    SecuritySchemeType,
    Server,
    ServerVariable,
    Tag,
    Type,
    Webhook,
)

__all__ = [
    'APIKeySecurityScheme',
    'AuthorizationCodeOAuthFlow',
    'Callback',
    'ClientCredentialsFlow',
    'Components',
    'Contact',
    'CookieParameter',
    'Discriminator',
    'DocumentRoot',
    'Encoding',
    'Example',
    'ExternalDocumentation',
    'Header',
    'HeaderParameter',
    'HTTPSecurityScheme',
    'ImplicitOAuthFlow',
    'Info',
    'License',
    'Link',
    'MediaType',
    'OAuth2SecurityScheme',
    'OAuthFlows',
    'OpenAPI',
    'OpenIdConnectSecurityScheme',
    'Operation',
    'Parameter',
    'ParameterLocation',
    'ParameterStyle',
    'PasswordOAuthFlow',
    'PathItem',
    'PathParameter',
    'Paths',
    'QueryParameter',
    'Reference',
    'RequestBody',
    'Response',
    'Responses',
    'Schema',
    'SecurityRequirement',
    'SecurityScheme',
    'SecuritySchemeType',
    'Server',
    'ServerVariable',
    'Tag',
    'Type',
    'Webhook',
    'XML',
]

_DIALECT_3_1 = 'https://spec.openapis.org/oas/3.1/dialect/base'


class OpenAPI(DocumentRoot):
    """OpenAPI 3.1 root document."""

    openapi: Annotated[str, StringConstraints(pattern=r'^3\.1\.\d+(-.+)?$')]
    jsonSchemaDialect: str | None = _DIALECT_3_1

    def upgrade(self) -> tuple[v3_2.OpenAPI, list[str]]:
        """Upgrade this document to OpenAPI 3.2.

        Every 3.1 object is valid 3.2 and both versions share the object
        models, so the parsed objects carry over as they are; only the version
        string and the default dialect change.

        Returns:
            The 3.2 document and the (always empty) list of upgrade warnings.
        """
        data = {
            field.alias or name: getattr(self, name)
            for name, field in type(self).model_fields.items()
            if name in self.model_fields_set
        }
        data.update(self.model_extra or {})

        # Keep the patch version and any pre-release suffix: 3.1.1 -> 3.2.1.
        data['openapi'] = re.sub(r'^3\.1\.', '3.2.', self.openapi)
        if data.get('jsonSchemaDialect') == _DIALECT_3_1:
            # The 3.1 default dialect, spelled out: take the 3.2 default.
            del data['jsonSchemaDialect']

        return v3_2.OpenAPI.model_validate(data), []
